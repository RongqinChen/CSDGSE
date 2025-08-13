for enc_dim in 20 22
do
for poly_method in rrwp chebyshev bernstein
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_zincfull.py --cfg configs/zincfull.grit.yaml --poly_method $poly_method --enc_dim $enc_dim

done
done
