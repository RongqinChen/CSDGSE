for enc_dim in 16
do
for poly_method in rrwp
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_zincfull.py --cfg configs/zincfull.ppgn.yaml --poly_method $poly_method --enc_dim $enc_dim 

done
done

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_zincfull.py --cfg configs/zincfull.ppgn.distconn_3.yaml --enc_dim 8

