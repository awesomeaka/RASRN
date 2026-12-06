import numpy as np
import torch
from tqdm import tqdm


def compute_img_result(dataloader, net, device):
    binary_codes, labels = [], []
    net.eval()
    for img, tag, true_label, label, _ in tqdm(dataloader):
        labels.append(label)
        binary_codes.append(net(img.to(device)).data.cpu())
    return torch.cat(binary_codes).sign(), torch.cat(labels)


def compute_tag_result(dataloader, net, device):
    binary_codes, labels = [], []
    net.eval()
    for img, tag, true_label, label, _ in tqdm(dataloader):
        labels.append(label)
        binary_codes.append(net(tag.float().to(device)).data.cpu())
    return torch.cat(binary_codes).sign(), torch.cat(labels)


def CalcHammingDist(B1, B2):
    q = B2.shape[1]
    return 0.5 * (q - torch.matmul(B1, B2.transpose(0, 1)))


def calc_map_k(rB, qB, retrieval_label, query_label, k=None):
    if isinstance(qB, np.ndarray):
        qB = torch.from_numpy(qB)
    if isinstance(rB, np.ndarray):
        rB = torch.from_numpy(rB)
    if isinstance(query_label, np.ndarray):
        query_label = torch.from_numpy(query_label)
    if isinstance(retrieval_label, np.ndarray):
        retrieval_label = torch.from_numpy(retrieval_label)

    qB, rB, query_label, retrieval_label = [
        x.cuda().to(dtype=torch.float64) for x in [qB, rB, query_label, retrieval_label]
    ]
    num_query = query_label.shape[0]
    if k is None:
        k = retrieval_label.shape[0]

    mean_ap = 0.0
    valid_query = num_query
    gnd_all = (query_label.mm(retrieval_label.t()) > 0).type(torch.float).squeeze().cuda()
    for i in tqdm(range(num_query)):
        gnd = gnd_all[i, :]
        total_relevant = torch.sum(gnd)
        if total_relevant == 0:
            valid_query -= 1
            continue
        hamm = CalcHammingDist(qB[i, :], rB)
        _, order = torch.sort(hamm)
        order.squeeze_()
        gnd = gnd[order]
        total = min(k, int(total_relevant))
        count = torch.arange(1, total + 1).type(torch.float)
        index = torch.nonzero(gnd)[:total].squeeze().type(torch.float) + 1.0
        mean_ap += torch.mean(count.cuda() / index.cuda())
    return mean_ap / valid_query


def calculate_precision_at_k(qB, rB, query_L, retrieval_L, k=None):
    if isinstance(qB, np.ndarray):
        qB = torch.from_numpy(qB)
    if isinstance(rB, np.ndarray):
        rB = torch.from_numpy(rB)
    if isinstance(query_L, np.ndarray):
        query_L = torch.from_numpy(query_L)
    if isinstance(retrieval_L, np.ndarray):
        retrieval_L = torch.from_numpy(retrieval_L)

    qB = qB.cuda().float()
    rB = rB.cuda().float()
    query_L = query_L.cuda().float()
    retrieval_L = retrieval_L.cuda().float()

    num_query = query_L.shape[0]
    num_retrieval = retrieval_L.shape[0]
    if k is None:
        k = num_retrieval

    all_precisions = []
    gnd_all = (query_L @ retrieval_L.T > 0).float()
    hamm_dist = CalcHammingDist(qB, rB)
    for i in tqdm(range(num_query), desc="Calculating Precision@K Curve"):
        _, order = torch.sort(hamm_dist[i])
        order = order[:k]
        sorted_gnd = gnd_all[i, :][order]
        cumulative_correct = torch.cumsum(sorted_gnd, dim=0)
        precision_at_k = cumulative_correct / torch.arange(1, k + 1, device=qB.device)
        all_precisions.append(precision_at_k.cpu().numpy())
    if not all_precisions:
        return np.zeros(k)
    return np.mean(np.array(all_precisions), axis=0)


def calculate_recall_at_k(qB, rB, query_L, retrieval_L, k=None):
    if isinstance(qB, np.ndarray):
        qB = torch.from_numpy(qB)
    if isinstance(rB, np.ndarray):
        rB = torch.from_numpy(rB)
    if isinstance(query_L, np.ndarray):
        query_L = torch.from_numpy(query_L)
    if isinstance(retrieval_L, np.ndarray):
        retrieval_L = torch.from_numpy(retrieval_L)

    qB = qB.cuda().float()
    rB = rB.cuda().float()
    query_L = query_L.cuda().float()
    retrieval_L = retrieval_L.cuda().float()

    num_query = query_L.shape[0]
    num_retrieval = retrieval_L.shape[0]
    if k is None:
        k = num_retrieval

    all_recalls = []
    gnd_all = (query_L @ retrieval_L.T > 0).float()
    hamm_dist = CalcHammingDist(qB, rB)
    for i in tqdm(range(num_query), desc="Calculating Recall@K Curve"):
        gnd = gnd_all[i, :]
        num_true_neighbors = gnd.sum()
        if num_true_neighbors == 0:
            all_recalls.append(np.zeros(k))
            continue
        _, order = torch.sort(hamm_dist[i])
        order = order[:k]
        sorted_gnd = gnd[order]
        cumulative_correct = torch.cumsum(sorted_gnd, dim=0)
        recall_at_k = cumulative_correct / num_true_neighbors
        all_recalls.append(recall_at_k.cpu().numpy())
    if not all_recalls:
        return np.zeros(k)
    return np.mean(np.array(all_recalls), axis=0)
