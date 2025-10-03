import os
import tqdm
import torch
from utils.weibo21_clip_dataloader import bert_data as weibo21_data
from utils.utils import Averager, metrics, Recorder, clipdata2gpu
from utils.utils import metricsTrueFalse
from model.zqf_model import zqfMODEL
import torch.nn.functional as F
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
class Trainer():
    def __init__(self,
                 emb_dim,
                 mlp_dims,
                 bert,
                 use_cuda,
                 lr,
                 dropout,
                 train_loader,
                 val_loader,
                 test_loader,
                 category_dict,
                 weight_decay,
                 save_param_dir,
                 log_path,
                 loss_weight=[1, 0.006, 0.009, 5e-5],
                 early_stop=5,
                 epoches=100
                 ):
        self.lr = lr
        self.weight_decay = weight_decay
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.early_stop = early_stop
        self.epoches = epoches
        self.category_dict = category_dict
        self.loss_weight = loss_weight
        self.use_cuda = use_cuda
        self.log_path = log_path
        self.emb_dim = emb_dim
        self.mlp_dims = mlp_dims
        self.bert = bert
        self.dropout = dropout
        if not os.path.exists(save_param_dir):
            self.save_param_dir = os.makedirs(save_param_dir)
        else:
            self.save_param_dir = save_param_dir

    def train(self):
        self.model = zqfMODEL(self.emb_dim, self.mlp_dims, self.bert, 320, self.dropout)
        if self.use_cuda:
            self.model = self.model.cuda()
        loss_fn = torch.nn.BCELoss()
        optimizer = torch.optim.Adam(params=self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.98)
        recorder = Recorder(self.early_stop)
        for epoch in range(self.epoches):

            self.model.train()
            train_data_iter = tqdm.tqdm(self.train_loader)
            avg_loss = Averager()
            for step_n, batch in enumerate(train_data_iter):
                batch_data = clipdata2gpu(batch)
                label = batch_data['label']

                label0,label1,label2,label3,label4,label5 = self.model(**batch_data)
                # print("label0", label0.shape)
                # print("label", label.shape)
                loss0 = loss_fn(label0, label.float())
                loss1 = loss_fn(label1, label.float())
                loss2 = loss_fn(label2, label.float())
                loss3 = loss_fn(label3, label.float())
                loss4 = loss_fn(label4, label.float())
                loss5 = loss_fn(label5, label.float())

                loss = 0.5*loss0+0.1*loss1+0.1*loss2+0.2*loss3+0.5*loss4+0.5*loss5
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if (scheduler is not None):
                    scheduler.step()
                avg_loss.add(loss.item())
            print('Training Epoch {}; Loss {}; '.format(epoch + 1, avg_loss.item()))
            results0 = self.test(self.val_loader)
            with open(f'result/{self.log_path}.log', 'a') as f:
                f.write(f"{epoch}:---{results0}\n")  # 自行格式化字符串
            mark = recorder.add(results0)
            if mark == 'save':
                print("----- self.save_param_dir", self.save_param_dir)
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_param_dir, 'parameter_zqf.pkl'))
            elif mark == 'esc':
                break
            else:
                continue
        self.model.load_state_dict(torch.load(os.path.join(self.save_param_dir, 'parameter_zqf.pkl')))
        print("开始进行最后的测试")
        results0 = self.test(self.val_loader)
        with open(f'result/{self.log_path}.log', 'a') as f:
            f.write(f"fianl: ---{results0}\n")  # 自行格式化字符串
        return results0, os.path.join(self.save_param_dir, 'parameter_zqf.pkl')

    def test(self, dataloader):
        pred = []
        label = []
        category = []
        self.model.eval()
        data_iter = tqdm.tqdm(dataloader)
        for step_n, batch in enumerate(data_iter):
            with torch.no_grad():
                batch_data = clipdata2gpu(batch)
                batch_label = batch_data['label']
                batch_category = batch_data['category']
                _ ,_ ,_ ,_ ,_ ,batch_label_pred= self.model(**batch_data)

                label.extend(batch_label.detach().cpu().numpy().tolist())
                pred.extend(batch_label_pred.detach().cpu().numpy().tolist())
                category.extend(batch_category.detach().cpu().numpy().tolist())

        metric_res = metricsTrueFalse(label, pred, category, self.category_dict)
        return metric_res


class Run():
    def __init__(self,
                 config
                 ):
        self.configinfo = config

        self.use_cuda = config['use_cuda']
        self.model_name = config['model_name']
        self.lr = config['lr']
        self.batchsize = config['batchsize']
        self.emb_type = config['emb_type']
        self.emb_dim = config['emb_dim']
        self.max_len = config['max_len']
        self.num_workers = config['num_workers']
        self.vocab_file = config['vocab_file']
        self.early_stop = config['early_stop']
        self.bert = config['bert']
        self.root_path = config['root_path']
        self.mlp_dims = config['model']['mlp']['dims']
        self.dropout = config['model']['mlp']['dropout']
        self.seed = config['seed']
        self.weight_decay = config['weight_decay']
        self.epoch = config['epoch']
        self.save_param_dir = config['save_param_dir']
        self.dataset = config['dataset']
        self.log_path = config['log_path']
        self.root_path = '../Weibo_21/'
        self.train_path =r"data/weibo21/train_2_domain.csv"#weibo21
        self.val_path = r"data/weibo21/val_2_domain.csv"#weibo21
        self.test_path = r"data/weibo21/test_2_domain.csv"#weibo21
        self.category_dict = {
                "科技": 0,
                "军事": 1,
                "教育考试": 2,
                "灾难事故": 3,
                "政治": 4,
                "医药健康": 5,
                "财经商业": 6,
                "文体娱乐": 7,
                "社会生活": 8
            }

    def get_dataloader(self,dataset):
        loader = weibo21_data(max_len=self.max_len, batch_size=self.batchsize, vocab_file=self.vocab_file,
                              category_dict=self.category_dict, num_workers=self.num_workers)

        train_loader = loader.load_data(self.train_path,r"Weibo_21/train_loader.pkl",r"Weibo_21/train_clip_loader.pkl",True)
        val_loader = loader.load_data(self.val_path,r"Weibo_21/val_loader.pkl",r"Weibo_21/val_clip_loader.pkl",False)
        test_loader = loader.load_data(self.test_path,r"Weibo_21/test_loader.pkl",r"Weibo_21/test_clip_loader.pkl",False)

        return train_loader, val_loader, test_loader

    def main(self):
        train_loader, val_loader, test_loader = self.get_dataloader(self.dataset)

        if self.model_name == 'my_model':
            trainer = Trainer(log_path = self.log_path,emb_dim=self.emb_dim, mlp_dims=self.mlp_dims, bert=self.bert,
                                   use_cuda=self.use_cuda, lr=self.lr, train_loader=train_loader, dropout=self.dropout,
                                   weight_decay=self.weight_decay, val_loader=val_loader, test_loader=test_loader,
                                   category_dict=self.category_dict, early_stop=self.early_stop, epoches=self.epoch,
                                   save_param_dir=os.path.join(self.save_param_dir, self.model_name))

        trainer.train()

