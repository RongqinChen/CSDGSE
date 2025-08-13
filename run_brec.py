import os
import torch
import argparse
import time

from torch.nn import CosineEmbeddingLoss
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from loguru import logger

from datasets.brec import BRECDataset
from models.network import network_dict
from utils import load_cfg, cfg
import torch_geometric


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='BREC')
    parser.add_argument('--cfg', dest='cfg_file', type=str, default='configs/brec.grit.yaml')
    parser.add_argument('--poly_method', type=str)
    parser.add_argument('--enc_dim', type=int)
    parser.add_argument('--num_relabel', default=32)
    parser.add_argument('--p_norm', default=2)
    parser.add_argument('--output_dim', default=16)
    parser.add_argument('--epsilon_matrix', default=1e-7)
    parser.add_argument('--epsilon_cmp', default=1e-6)
    parser.add_argument('--sample_num', default=400)
    parser.add_argument('--epoch', default=20)
    parser.add_argument('--margin', default=0.0)
    parser.add_argument('--lr', default=1e-4)
    parser.add_argument('--threshold', default=72.34)
    parser.add_argument('--batch_size', default=32)
    parser.add_argument('--weight_decay', default=1e-5)
    parser.add_argument('--loss_threshold', default=0.2)
    parser.add_argument('--log_flag', action="store_true")
    parser.add_argument('--seed', type=int)
    return parser.parse_args()


def make_model():
    gnn = network_dict[cfg.model.name]()
    return gnn


def preprocess_dataset(args: argparse.Namespace, idx):
    begin1, end1 = idx * args.num_relabel * 2, (idx + 1) * args.num_relabel * 2
    dataset_traintest = BRECDataset(range(begin1, end1))
    begin2, end2 = (idx + args.sample_num) * args.num_relabel * 2, (idx + args.sample_num + 1) * args.num_relabel * 2
    dataset_reliability = BRECDataset(range(begin2, end2))
    dataset_traintest = [cfg.dataset.inmemory_transform(data) for data in dataset_traintest]
    dataset_reliability = [cfg.dataset.inmemory_transform(data) for data in dataset_reliability]
    return dataset_traintest, dataset_reliability


@torch.no_grad()
def T2_calculation(dataloader, model, device, args: argparse.Namespace):
    model.eval()
    pred0_list = []
    pred1_list = []
    for data in dataloader:
        pred = model(data.to(device))["graph_pred"].detach()
        pred0_list.extend(pred[0::2, :])
        pred1_list.extend(pred[1::2, :])

    X = torch.cat([x.reshape(1, -1) for x in pred0_list], dim=0).T
    Y = torch.cat([x.reshape(1, -1) for x in pred1_list], dim=0).T
    if args.log_flag:
        logger.info(f"X_mean = {torch.mean(X, dim=1)}")
        logger.info(f"Y_mean = {torch.mean(Y, dim=1)}")
    D = X - Y
    D_mean = torch.mean(D, dim=1).reshape(-1, 1)
    S = torch.cov(D)
    inv_S = torch.linalg.pinv(S)
    return torch.mm(torch.mm(D_mean.T, inv_S), D_mean)


def train(dataloader, model, loss_func, device, optimizer, scheduler, args):
    model.train()
    y = torch.tensor([-1] * (args.batch_size // 2)).to(device)
    for _ in range(args.epoch):
        loss_all = 0
        for data in dataloader:
            optimizer.zero_grad()
            pred = model(data.to(device))["graph_pred"]
            loss = loss_func(pred[0::2, :], pred[1::2, :], y)
            loss.backward()
            optimizer.step()
            loss_all += len(pred) / 2 * loss.item()

        loss_all /= args.num_relabel
        if loss_all < args.loss_threshold:
            if args.log_flag:
                logger.info("Early Stop Here")
            break
        scheduler.step(loss_all)


def run(device, data_dict, args: argparse.Namespace):
    time_start = time.process_time()
    cnt = 0
    correct_list = []
    fail_in_reliability = 0
    loss_func = CosineEmbeddingLoss(margin=args.margin)

    for data_name, data_range in data_dict.items():
        logger.info(f"--- {data_name} part starting ---")

        cnt_part = 0
        fail_in_reliability_part = 0
        start = time.process_time()
        for idx in tqdm(range(data_range[0], data_range[1])):
            model = make_model().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
            dataset_traintest, dataset_reliability = preprocess_dataset(args, idx)
            traintest_loader = DataLoader(dataset_traintest, batch_size=args.batch_size, shuffle=False)
            reliability_loader = DataLoader(dataset_reliability, batch_size=args.batch_size, shuffle=False)
            train(traintest_loader, model, loss_func, device, optimizer, scheduler, args)
            T_square_traintest = T2_calculation(traintest_loader, model, device, args)
            T_square_reliability = T2_calculation(reliability_loader, model, device, args)

            isomorphic_flag = False
            reliability_flag = False
            if T_square_traintest.item() > args.threshold and not \
                    torch.isclose(T_square_traintest, T_square_reliability, atol=args.epsilon_cmp):
                isomorphic_flag = True
            if T_square_reliability.item() < args.threshold:
                reliability_flag = True

            if isomorphic_flag:
                cnt += 1
                cnt_part += 1
                correct_list.append(idx - data_range[0])
            else:
                # print("error:", idx - data_range[0])
                pass
            if not reliability_flag:
                fail_in_reliability += 1
                fail_in_reliability_part += 1

        end = time.process_time()
        time_cost_part = round(end - start, 2)
        logger.info(f"{data_name} part costs time {time_cost_part}.")
        logger.info(f"Correct in {cnt_part} / {data_range[1] - data_range[0]}.")
        logger.info(f"Fail in reliability: {fail_in_reliability_part} / {data_range[1] - data_range[0]}")

    time_end = time.process_time()
    time_cost = round(time_end - time_start, 2)
    logger.info(f"evaluation time cost: {time_cost}")

    accuracy = round(cnt / args.sample_num, 2)
    logger.info(f"Correct in {cnt} / {args.sample_num}, Acc = {accuracy}")

    logger.info(f"Fail in reliability: {fail_in_reliability} / {args.sample_num}")
    logger.info(correct_list)

    summary_filepath = "results/brec/summary.csv"
    first_run = not os.path.exists(summary_filepath)
    logger.add(summary_filepath, format="{message}", encoding="utf-8")
    if first_run:
        logger.info("Config,Real_correct,Correct,Fail,output_dim,batch_size,learning_rate,weight_decay,seed")
    cfg_name = '.'.join(args.cfg_file.split('.')[1:-1])
    logger.info(f"{cfg_name}.{args.poly_method}.{args.enc_dim:02d},{cnt-fail_in_reliability},{cnt},{fail_in_reliability},{args.output_dim},{args.batch_size},{args.lr},{args.weight_decay},{args.seed}")  # noqa


def main():
    args = parse_args()
    data_dict = {
        "Basic": (0, 60),
        "Regular": (60, 160),
        "Extension": (160, 260),
        "CFI": (260, 360),
        # "4-Vertex_Condition": (360, 380),  ## PPGN failed in this subset
        # "Distance_Regular": (380, 400),    ## PPGN failed in this subset
    }

    torch_geometric.seed_everything(args.seed)
    torch.backends.cudnn.deterministic = True

    cfg = load_cfg(args)
    cfg.model.num_tasks = args.output_dim
    logger.remove(handler_id=None)
    cfg_name = '.'.join(args.cfg_file.split('.')[1:-1])
    print(cfg.dataset.inmemory_transform)
    logger.add(f"results/brec/{cfg_name}.{args.poly_method}.{args.enc_dim:02d}.txt", rotation="5MB", format="{message}", encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run(device, data_dict, args)


if __name__ == "__main__":
    main()
