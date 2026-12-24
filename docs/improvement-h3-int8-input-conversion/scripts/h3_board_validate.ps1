# H3, step 5: on-board validation of one model with the five input files of the design (README_STEP5.md).
#
# The board must already run the X-CUBE-AI validation firmware generated for tmp_h3_9_5_<Rep>.tflite
# (same network name "network", compression none, inputs and outputs allocated in the activation buffer,
# as in the August project). One firmware holds one model: run this script once per repetition,
# after flashing the matching firmware.
#
# Input files (already copied to C:\Users\KIIT\h3_board by the WSL commands of the procedure):
#   x_test_float                float input, converted by the tool (arm A)
#   rep<Rep>_<variant>_u8       uint8 bytes of the four variants (arm B)
#
# Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File h3_board_validate.ps1 -Rep 0
#   (optional: -Com COM7 to force the port; by default the ST-Link virtual COM port is found by its name)
#
# The complete output of every call is kept in C:\Users\KIIT\h3_board\board_rep<Rep>_<input>.log.
# The last lines are printed here, with the accuracy table of the board and the agreement with the original model (X-cross).
param([Parameter(Mandatory = $true)][int]$Rep, [string]$Com = "")

$AI = "C:\Users\KIIT\STM32Cube\Repository\Packs\STMicroelectronics\X-CUBE-AI\8.1.0\Utilities\windows\stm32ai.exe"
$D = "C:\Users\KIIT\h3_board"
$model = "$D\h3_board_models\tmp_h3_9_5_$Rep.tflite"
$inputs = "$D\h3_board_inputs"

if (-not (Test-Path $AI)) { throw "stm32ai.exe not found: $AI" }
if (-not (Test-Path $model)) { throw "model not found: $model" }

$ports = @([System.IO.Ports.SerialPort]::GetPortNames())
"Serial ports: $($ports -join ', ')"
if ($Com) {
    if ($ports -notcontains $Com) { throw "Port $Com not found among: $($ports -join ', ')" }
    $COM = $Com
} else {
    # The PC has several Bluetooth COM ports: pick the ST-Link virtual COM port by its name.
    $cands = @(Get-CimInstance Win32_SerialPort | Where-Object { $_.Name -match 'STLink|ST-Link|STMicroelectronics' })
    if ($cands.Count -ne 1) { throw "Expected exactly one ST-Link virtual COM port, found $($cands.Count). Pass it with -Com COMx." }
    $COM = $cands[0].DeviceID
}
"Using port $COM"

$names = @("x_test_float",
           "rep${Rep}_trunc_noclip_u8",
           "rep${Rep}_trunc_clip_u8",
           "rep${Rep}_round_noclip_u8",
           "rep${Rep}_round_clip_u8")

foreach ($v in $names) {
    "=== rep$Rep $v"
    $log = "$D\board_rep${Rep}_$v.log"
    "n" | & $AI validate -m $model --type tflite --name network --compression none --allocate-inputs --allocate-outputs --mode stm32 --desc "${COM}:115200" -vi "$inputs\$v.npy" -vo "$inputs\y_test_onehot.npy" --classifier -o "$D\out_rep$Rep" -w "$D\ws_rep$Rep" 2>&1 | Tee-Object -FilePath $log | Select-Object -Last 30
}
"Logs saved in $D"
