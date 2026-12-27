#!/bin/bash
# one process at a time
G=C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks/A/go.sh
bash $G check.py 8 0 '{"on":[1024,256],"off":[128,128],"free":64,"share":false}' runs/arch_wheel_c4_K0.5_D8_lr0.4.npy
bash $G sur.py 8 0 1.0 '[["A1024/256","dir",1024,256,256,256,0,64,[0.28,0.4]],["exact","exact",0,0,0,0,0,0,[0.28]]]'
for s in 1 2; do bash $G sur.py 8 $s 1.0 '[["exact","exact",0,0,0,0,0,0,[0.28,0.4]],["base1024","med",1024,1024,512,512,0,128,[0.28,0.4]],["A1024/256","dir",1024,256,256,256,0,64,[0.28,0.4]],["A512/128","dir",512,128,128,128,0,128,[0.28,0.4]]]'; done
bash $G check.py 32 0 '{"on":[1024,256],"off":[128,128],"free":64,"share":false}' runs/arch_wheel_c4_K0.5_D32_lr0.4.npy
