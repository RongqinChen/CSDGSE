for seed in 100 200 300 400 500 600 700 800 900 1000
do
CUDA_VISIBLE_DEVICES=0 python run_brec.py --cfg configs/brec.ppgn.spd.yaml --seed $seed --enc_dim 1 --poly_method no
CUDA_VISIBLE_DEVICES=0 python run_brec.py --cfg configs/brec.ppgn.rd.yaml  --seed $seed --enc_dim 2 --poly_method no
done


for poly_method in rrwp cheb bern
do
for enc_dim in 2 4 6 8 10 12
do
for seed in 100 200 300 400 500 600 700 800 900 1000
do

CUDA_VISIBLE_DEVICES=0 python run_brec.py --cfg configs/brec.ppgn.poly.yaml --poly_method $poly_method --enc_dim $enc_dim --seed $seed

done
done
done
