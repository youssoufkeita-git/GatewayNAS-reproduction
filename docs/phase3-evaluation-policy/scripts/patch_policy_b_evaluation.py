"""
Phase-3 experimental patch: Policy B evaluation for Algorithm 3's search loop.

WHAT THIS CHANGES
Replaces ONLY evaluate_architecture_process (the inner method that trains one
candidate architecture and reports its val_accuracy). Everything else in the
official, unmodified GatewayNAS.py is untouched:
  - evaluate_architecture (the Process/Queue wrapper, its empty-queue fallback,
    and Process spawning) is called exactly as in the official code.
  - search_process (Algorithm 3's search loop) is entirely unaware of the swap
    -- it only ever calls self.evaluate_architecture(k, c) and receives a
    single rounded float back, exactly as before.
  - build_search_space (Algorithm 1) is not touched at all.
  - limit_search_space_according_gateway_resources (Algorithm 2) is WRAPPED,
    not modified: the original call happens first and unchanged, then --
    ONLY if policy_b_verbose is set -- one extra diagnostic print reports how
    many candidates it kept. This does not alter its behavior or return value.

CONTRACT PRESERVED (verified below, contract-only, no real training required)
  - Same signature: (self, q, k, c).
  - Same return channel and format: q.put(np.around(<float>, decimals=3)).
  - Same quantization/compile sequence per model as the official code
    (self.model(k, c)[0] -> tfmot.quantization.keras.quantize_model ->
    self.compile_model(model, self.search_learning_rate)), just done
    self.epochs_to_evaluate times with a FRESH model (fresh weights) and
    epochs=1 each time instead of once with self.epochs_to_evaluate
    sequential epochs on the same model.
  - Feasibility / RAM-Flash-MACC rejection of invalid architectures is
    Algorithm 1's job (evaluate_params_of_architecture_process), not
    Algorithm 3's -- unaffected by this patch, out of scope for its tests.

DESIGN DECISION: crash handling stays exactly as official (partial-failure
NOT supported). If any one of the epochs_to_evaluate independent runs raises
inside this method, the whole call raises, the subprocess dies without
calling q.put(...), and the outer evaluate_architecture's empty-queue
fallback treats it as accuracy = 0 -- the SAME binary "value or zero"
contract the official code already has for evaluate_params_of_architecture.
No partial-failure averaging (e.g. degrading to 2-of-3 runs) is introduced.

SEED INDEPENDENCE: no global TF/NumPy seed is set anywhere in the official
GatewayNAS.py (confirmed in the Algorithm 1-3 audit, Finding A.2), so calling
self.model(k, c) three times in sequence already produces three independently
-initialized models with no extra seeding work needed here.

WHY NOT A SIMPLE CANDIDATE COUNTER FOR LOGGING: evaluate_architecture (the
official wrapper) forks a NEW OS process for EVERY call to
evaluate_architecture_process. Any Python attribute this method increments on
`self` lives only inside that one short-lived forked process and is lost the
moment it exits -- it is NOT visible to search_process's own process, let
alone the next candidate's fresh fork, so an instance-attribute counter would
never actually accumulate across candidates. Instead, each call generates its
own short random tag locally (safe: no cross-process state needed) so its
three per-run log lines and its mean line can be grouped unambiguously, even
if the same (k, c) is legitimately re-evaluated later in the search (which
Algorithm 3 can do when a proposed k-bar repeats near termination).
SPLIT="nas" REQUIREMENT (stratified-reproduction GatewayNAS.py only):
The stratified-reproduction version of load_training_and_validation_sets takes
an optional split parameter ("nas" or "final") selecting which manifest files
to read, defaulting to split="final" if not given. The official (unpatched)
evaluate_architecture_process in that version explicitly passes split="nas".
This patch MUST do the same -- omitting it would silently train Policy B's
candidates on the FINAL-TRAINING manifest during the search, not the
search-time manifest, corrupting the whole search. The non-stratified,
manifest-free GatewayNAS.py (used for the initial VWW search/Step 2/Step 3
runs before this was discovered) does not have this parameter at all, and
calling load_training_and_validation_sets with split="nas" against that
version raises a TypeError -- so this patch's call below is only compatible
with the stratified-reproduction GatewayNAS.py, which is what Steps 2-3 must
be re-run against for a fair comparison to the (k=7,c=2)/76.14% baseline.
"""
import types
import inspect
import uuid
import numpy as np


def _evaluate_architecture_process_policy_b(self, q, k, c):
    verbose = getattr(self, "policy_b_verbose", False)  # opt-in only; default matches official silence
    call_tag = uuid.uuid4().hex[:8] if verbose else None
    # Only pass split="nas" if this GatewayNAS.py actually supports it (the
    # stratified-reproduction version does; the plain official version does
    # not) -- checked once via signature inspection rather than a bare
    # try/except, so a real error inside load_training_and_validation_sets
    # itself is never silently swallowed.
    accepts_split = "split" in inspect.signature(self.load_training_and_validation_sets).parameters
    accs = []
    for i in range(self.epochs_to_evaluate):
        if accepts_split:
            train_ds, validation_ds = self.load_training_and_validation_sets(self.search_batch_size, cache=self.cache, split="nas")
        else:
            train_ds, validation_ds = self.load_training_and_validation_sets(self.search_batch_size, cache=self.cache)
        if verbose and i == 0:
            print(f"[POLICY_B_LOG] (k={k}, c={c}) GatewayNAS.py {'supports' if accepts_split else 'does NOT support'} "
                  f"split= parameter; {'using split=nas' if accepts_split else 'calling without split (non-stratified version)'}", flush=True)
        model = self.model(k, c)[0]
        import tensorflow_model_optimization as tfmot
        model = tfmot.quantization.keras.quantize_model(model)
        self.compile_model(model, self.search_learning_rate)
        hist = model.fit(train_ds, epochs=1, validation_data=validation_ds, validation_freq=1)
        acc = hist.history['val_accuracy'][0]
        accs.append(acc)
        if verbose:
            # print(), not an in-memory attribute: evaluate_architecture_process runs inside a
            # forked child process (search_process forks per-candidate evaluate_architecture calls),
            # so any list/attribute appended here is invisible to the parent after the fork returns.
            # stdout is inherited across the fork and observable in the parent's terminal/log, same
            # pattern already verified working in the N=10 real-hardware measurement script.
            print(f"[POLICY_B_LOG][{call_tag}] (k={k}, c={c}) independent run {i}: val_accuracy={acc:.4f}", flush=True)
    mean_acc = sum(accs) / len(accs)
    if verbose:
        print(f"[POLICY_B_LOG][{call_tag}] (k={k}, c={c}) MEAN of {len(accs)} runs: {mean_acc:.4f} -> reported f(k,c)={round(mean_acc, 3)}", flush=True)
    q.put(np.around(mean_acc, decimals=3))


def apply_policy_b_patch(nas_instance):
    """Monkey-patches ONE GatewayNAS instance to use Policy B evaluation.
    The official GatewayNAS.py file itself is never modified.

    Also wraps (does not modify the logic of) limit_search_space_according_
    gateway_resources so that, only when nas_instance.policy_b_verbose is set,
    one extra line reports how many candidates Algorithm 2 kept -- needed to
    cross-check whether a Step-2 run stopped by natural exhaustion or by the
    outer timeout, without altering Algorithm 2's own behavior."""
    nas_instance.evaluate_architecture_process = types.MethodType(
        _evaluate_architecture_process_policy_b, nas_instance
    )

    original_limit = nas_instance.limit_search_space_according_gateway_resources

    def _wrapped_limit(self):
        original_limit()  # unmodified official call; closure captures the pre-patch bound method
        if getattr(self, "policy_b_verbose", False):
            print(f"[POLICY_B_LOG] Algorithm 2 kept {len(self.search_space)} candidate(s) in S_alpha after cropping", flush=True)

    nas_instance.limit_search_space_according_gateway_resources = types.MethodType(_wrapped_limit, nas_instance)
    return nas_instance


if __name__ == "__main__":
    # Contract-only self-test: verifies the patched method is called correctly
    # and returns the right value/format, WITHOUT real training or real data --
    # same technique used in test_xi_mem_mechanism.py during the audit. Checks,
    # per the reviewed checklist: three independent 1-epoch trainings, three
    # DISTINCT model instances (fresh init, not the same object reused three
    # times), epochs=1 passed to fit() each time, quantize_model and
    # compile_model called once per instance, correct mean, and correct
    # return format. Step 2's real search covers integration with
    # search_process itself (items 1, 2, 6, 7), which this self-test cannot.
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    tfmo_stub = types.ModuleType("tensorflow_model_optimization")
    tfmo_stub.quantization = types.ModuleType("quantization")
    tfmo_stub.quantization.keras = types.ModuleType("keras")
    quantize_calls = []
    tfmo_stub.quantization.keras.quantize_model = lambda m: (quantize_calls.append(id(m)), m)[1]
    sys.modules["tensorflow_model_optimization"] = tfmo_stub
    sys.modules["tensorflow_model_optimization.python.core.keras.compat"] = types.ModuleType("compat")
    sys.modules["tensorflow_model_optimization.python.core.keras.compat"].keras = types.ModuleType("keras")
    sys.modules["tensorflow"] = types.ModuleType("tensorflow")
    sys.modules["tensorflow"].data = types.ModuleType("data")
    from multiprocessing import Queue
    from GatewayNAS import GatewayNAS

    dummy_x = np.zeros((4, 8, 8, 3)); dummy_y = np.zeros((4, 2))
    nas = GatewayNAS(max_ram=1, max_flash=1, max_macc=1, peak_power_consumption=1.0,
                      energy_budget=1.0, time_budget=1.0, x=dummy_x, y=dummy_y, path_to_images=None)
    nas.epochs_to_evaluate = 3

    fit_log = []          # (model_id, epochs_kwarg, accuracy)
    model_instances = []  # ids of every object returned by nas.model()
    compile_calls = []    # (model_id, learning_rate)
    controlled_accuracies = [0.50, 0.60, 0.70]

    class FakeHist:
        def __init__(self, acc): self.history = {'val_accuracy': [acc]}

    class FakeModel:
        def fit(self, *a, **kw):
            acc = controlled_accuracies[len(fit_log)]
            fit_log.append((id(self), kw.get('epochs'), acc))
            return FakeHist(acc)

    def fake_model_factory(k, c):
        m = FakeModel()
        model_instances.append(id(m))
        return (m,)

    def fake_compile(model, lr):
        compile_calls.append((id(model), lr))

    nas.load_training_and_validation_sets = lambda batch_size, cache: (None, None)
    nas.model = fake_model_factory
    nas.compile_model = fake_compile
    nas.search_learning_rate = 0.0123  # arbitrary marker value to confirm it's threaded through unchanged

    apply_policy_b_patch(nas)

    q = Queue()
    nas.evaluate_architecture_process(q, k=4, c=4)
    result = q.get()

    expected_mean = round(sum(controlled_accuracies) / 3, 3)
    n_distinct_models = len(set(model_instances))
    n_distinct_quantized = len(set(quantize_calls))
    epochs_args = [e for (_, e, _) in fit_log]
    lrs_used = set(lr for (_, lr) in compile_calls)

    print(f"Independent 1-epoch runs performed: {len(fit_log)} (expected 3)")
    print(f"Distinct model instances created: {n_distinct_models} (expected 3, i.e. NOT the same object reused)")
    print(f"epochs= argument passed to fit() each time: {epochs_args} (expected [1, 1, 1])")
    print(f"Distinct models passed through quantize_model: {n_distinct_quantized} (expected 3)")
    print(f"compile_model called {len(compile_calls)} times, learning_rate(s) used: {lrs_used} (expected {{0.0123}}, called 3x)")
    print(f"Per-run accuracies seen by the patch: {[a for (_, _, a) in fit_log]}")
    print(f"Returned value: {result}  (expected mean: {expected_mean})")

    ok = (
        len(fit_log) == 3
        and n_distinct_models == 3
        and epochs_args == [1, 1, 1]
        and n_distinct_quantized == 3
        and len(compile_calls) == 3
        and lrs_used == {0.0123}
        and abs(result - expected_mean) < 1e-9
    )
    print(f"\nCONTRACT CHECK: {'PASS' if ok else 'FAIL'}")
