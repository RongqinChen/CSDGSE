## PPGN + RRWP

for enc_dim in 6 8 10 12 14
do
for poly_method in rrwp 
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_qm9.py --cfg configs/qm9.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim
done
done


## PPGN + CSD

for enc_dim in 10 12 14 16 18
# enc_dim = conn_dim + poly_dim
# poly_dim: 5 7 9 11 13 since conn_dim:= 5
do
for poly_method in rrwp 
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_qm9.py --cfg configs/qm9.ppgn.connpoly.yaml --enc_dim $enc_dim 

done
done
