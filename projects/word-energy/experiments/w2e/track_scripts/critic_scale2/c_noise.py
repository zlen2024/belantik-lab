"""Surrogate of the sampled arm: Gaussian noise with the measured sd on P and on moments; optional warm-up bias a. OLD DEV."""
import a_train as A, sys
A.DATA={s:A.data(s) for s in range(3)}
A.go("noise8","shared",.5,8,(.2,.28,.4),sP=.19,sM=.53)
A.go("noise8_P_only","shared",.5,8,(.4,),sP=.19)
A.go("noise8_M_only","shared",.5,8,(.4,),sM=.53)
A.go("bias8","shared",.5,8,(.4,),a=.012)
