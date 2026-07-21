import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.models.base_model import Classifier_base

import numpy as np
from scipy.special import softmax


class S(Classifier_base):

    n_vtx_candidates = 1
    n_cpf_candidates = 1

    classes = {
        "b": ["label_b", "label_gbb", "label_bb", "label_leptonicb", "label_leptonicbc"],
        "c": ["label_c", "label_gcc", "label_cc"],
        "l": ["label_ud", "label_s"],
    }

    def __init__(self, config, hidden_dim = 100, **kwargs):
        super().__init__(config, **kwargs)

        self.num_classes = len(self.classes)

        global_dim, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()  

        input_dim = global_dim + cpf_dim + vtx_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)

        self.output_layer = nn.Linear(hidden_dim, self.num_classes)

        self.bn = nn.BatchNorm1d(input_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, inpt):
        global_features, cpf_features, _, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]

        cpf_first = cpf_features[:, 0, :]  
        vtx_first = vtx_features[:, 0, :]  

        x = torch.cat((global_features, cpf_first, vtx_first), dim=1)  
        x = self.bn(x)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))

        output = self.output_layer(x)

        return output

    def calculate_roc_list(
        self,
        predictions,
        truth,
    ):
        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            predictions = softmax(predictions, axis=-1)

        b_jets = truth == 0
        c_jets = truth == 1
        l_jets = truth == 2
        summed_jets = b_jets + c_jets + l_jets

        b_pred = predictions[:, 0]
        c_pred = predictions[:, 1]
        l_pred = predictions[:, 2]

        with np.errstate(divide='ignore', invalid='ignore'):
            bvsl = np.where((b_pred + l_pred) > 0, (b_pred) / (b_pred + l_pred), -1)
            bvsc = np.where((b_pred + c_pred) > 0, (b_pred) / (b_pred + c_pred), -1)
            cvsb = np.where((b_pred + c_pred) > 0, (c_pred) / (b_pred + c_pred), -1)
            cvsl = np.where((l_pred + c_pred) > 0, (c_pred) / (l_pred + c_pred), -1)
            bvsall = np.where(
                (b_pred + l_pred + c_pred) > 0, (b_pred) / (b_pred + l_pred + c_pred), -1
            )

        b_veto = (truth != 0) & (summed_jets != 0)
        c_veto = (truth != 1) & (summed_jets != 0)
        bc_veto = (truth != 0) & (truth != 1) & (summed_jets != 0)
        l_veto = (truth != 3) & (summed_jets != 0)
        no_veto = np.ones(b_veto.shape, dtype=bool)

        labels = ["bvsl", "bvsc", "cvsb", "cvsl", "bvsall"]
        discs = [bvsl, bvsc, cvsb, cvsl, bvsall]
        vetos = [c_veto, l_veto, l_veto, b_veto, no_veto]
        truths = [b_jets, b_jets, c_jets, c_jets, b_jets]
        xlabels = [
            "b-identification",
            "b-identification",
            "c-identification",
            "c-identification",
            "b-identification",
            ]
        ylabels = ["light mis-id.", "c mis-id", "b mis-id.", "light mis-id.", "mis-id."]

        return discs, truths, vetos, labels, xlabels, ylabels