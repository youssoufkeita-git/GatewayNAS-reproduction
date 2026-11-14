#!/bin/bash
# Lancer APRES "conda activate gatewaynas".
# 3 runs par dataset, protocole papier. Chaque run dans results/<dataset>/run<i>/. A lancer dans tmux depuis le dossier des scripts.
# Architectures du papier (Tableau IV) : VWW (8,3), CIFAR-10 (13,4), Melanoma (9,4), CWRU (6,4).
H=$(pwd)
VWW=~/workspace/GatewayNAS/archive/vww_datasets_reconstructed/visual_wake_words_full
CIF=~/workspace/GatewayNAS/active/datasets/CIFAR10
MEL=~/workspace/GatewayNAS/active/datasets/melanoma/melanoma_cancer_dataset
CWRU=${CWRU:-~/workspace/GatewayNAS/CWRU_unnormalized_backup}   # a verifier (find ~ -name x_train.npy)
run () {  # nom, commande train, commande test
  for i in 1 2 3; do
    d=$H/results/$1/run$i; mkdir -p $d; cd $d
    [ -f result.txt ] && continue
    eval "python $H/train.py $2" > log.txt 2>&1
    eval "python $H/test_int8.py $3" 2>&1 | grep "^TEST" > result.txt
    echo "$1 run$i : $(cat result.txt | tr '\n' ' ')" | tee -a $H/results/summary.txt
  done
}
mkdir -p $H/results
run cifar10  "image 13 4 $CIF/train 32"    "image $CIF/train $CIF/test 32"
run melanoma "image 9 4 $MEL/train 50"     "image $MEL/train $MEL/test 50"
run cwru     "ts 6 4 $CWRU"                "ts $CWRU"
run vww      "image 8 3 $VWW/maxi_train 50" "image $VWW/maxi_train $VWW/mini_val 50"
echo FINI | tee -a $H/results/summary.txt
