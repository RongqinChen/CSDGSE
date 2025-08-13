for enc_dim in 14 16 18
do
for poly_method in rrwp
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_zinc.py --cfg configs/zinc.grit.connpoly.yaml --poly_method $poly_method --enc_dim $enc_dim

done
done


for enc_dim in 8 10 12
do
for poly_method in rrwp
do

CUDA_VISIBLE_DEVICES=0 MACHINE=0 python run_zinc.py --cfg configs/zinc.grit.yaml --poly_method $poly_method --enc_dim $enc_dim

done
done
