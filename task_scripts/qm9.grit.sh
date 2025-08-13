for enc_dim in 10 12 14 16 18
do
for poly_method in rrwp 
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_qm9.py --cfg configs/qm9.grit.connpoly.yaml --poly_method $poly_method --enc_dim $enc_dim 
CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_qm9.py --cfg configs/qm9.grit.poly.yaml --poly_method $poly_method --enc_dim $enc_dim 

done
done
