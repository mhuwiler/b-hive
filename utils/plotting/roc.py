import os

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.cm import get_cmap
from sklearn.metrics import auc, roc_curve
from scipy.special import softmax

from utils.plotting.termplot import terminal_roc
from matplotlib.cm import get_cmap

color_set_name = "Dark2"
cmap = get_cmap(color_set_name)  # type: matplotlib.colors.ListedColormap
color_set_list = cmap.colors  # type: list

plt.style.use(hep.cms.style.CMS)


def plot_roc_list(
    discs,
    truths,
    vetos,
    labels,
    xlabels,
    ylabels,
    output_directory,
    pt_min,
    pt_max,
    name,
    xmin=0.0,ymin=1e-5,
    energy="13.6 TeV",
    save_numpy=True,
):
    color = color_set_list[0]
    AUC_arr = {}
    for disc, truth, veto, roc_label, xlabel, ylabel in zip(
        discs,
        truths,
        vetos,
        labels,
        xlabels,
        ylabels,
    ):
        try:
            fpr, tpr, _ = roc_curve(truth[veto], disc[veto])
        except ValueError as e:
            print(e)
            print(
                "Your ROC could not be plotted. Please check if this is not a debug set"
            )
            continue
        area = auc(fpr, tpr)
        AUC_arr[roc_label] = area
        if save_numpy:
            np.save(
                os.path.join(output_directory, f"roc_{name}_{roc_label}.npy"),
                np.array((fpr, tpr)),
            )
        for ext in ["png", "pdf"]:
            plot_name = os.path.join(output_directory, f"roc_{name}_{roc_label}.{ext}")
            plot_roc(
                [(fpr, tpr, area)],
                [roc_label],
                name,
                pt_min=pt_min,
                pt_max=pt_max,
                x_label=xlabel,
                y_label=ylabel,
                output_path=plot_name,
                colors=color,
                r_label=energy,
                xmin=xmin,ymin=ymin
            )
            
    np.save(
        os.path.join(output_directory, f"AUC_{name}_all.npy"),
        np.array(AUC_arr),
    )


# adapted from https://github.com/AlexDeMoor/DeepJet/blob/ParticleTransformer/scripts/plot_roc.py and https://github.com/AlexDeMoor/DeepJet/blob/ParticleTransformer/scripts/plot_roc.ipynb
def calculate_roc(truth, discriminator, veto, output_directory, dataset_key, name):
    fpr, tpr, _ = roc_curve(truth[veto], discriminator[veto])

    index = np.unique(fpr, return_index=True)[1]
    fpr = np.asarray([fpr[i] for i in sorted(index)])
    tpr = np.asarray([tpr[i] for i in sorted(index)])
    area = auc(fpr, tpr)
    return fpr, tpr, area


def plot_losses(
    train_loss, test_loss, output_dir, ran_epochs, nepochs,
    use_iterations=False,
    n_iters_per_save=None
):

    
    fig, ax = plt.subplots()
    ax.set_title("Losses")
    if use_iterations:
        ax.set_xlabel("Iterations")
        x_vals = np.arange(1, len(train_loss) + 1) * n_iters_per_save
    else:
        ax.set_xlabel("Epochs")
        x_vals = np.arange(1, len(train_loss) + 1)
    if train_loss is not None:
        ax.plot(
            x_vals,
            train_loss,
            '-d',
            label="Train",
            color="blue",
        )
    if test_loss is not None:
        ax.plot(
            x_vals,
            test_loss,
            '-s',
            label="Validation",
            color="orange",
        )
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid()
    fig.savefig(os.path.join(output_dir, "loss.pdf"))
    fig.savefig(os.path.join(output_dir, "loss.png"))


def plot_accuracy(
    train_acc, test_acc, output_dir, ran_epochs, nepochs,
    use_iterations=False,
    n_iters_per_save=None
):
    fig, ax = plt.subplots()
    if use_iterations:
        ax.set_xlabel("Iterations")
        x_vals = np.arange(1, len(train_acc) + 1)*n_iters_per_save
    else:
        ax.set_xlabel("Epochs")
        x_vals = np.arange(1, len(train_acc) + 1)
    ax.set_title("Accuracy")
    if train_acc is not None:
        ax.plot(
            x_vals,
            train_acc,
            '-d',
            label="Train",
            color="blue",
        )
    if test_acc is not None:
        ax.plot(
            x_vals,
            test_acc,
            '-s',
            label="Validation",
            color="orange",
        )
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid()
    fig.savefig(os.path.join(output_dir, "acc.pdf"))
    fig.savefig(os.path.join(output_dir, "acc.png"))


def plot_roc(
    roc_list,
    label_list,
    dataset_label=None,
    pt_min=None,
    pt_max=None,
    x_label="Tagging Efficiency",
    y_label="Mistagging rate",
    r_label=None,
    l_label="Preliminary",
    output_path="roc.pdf",
    colors=None,
    xmin=None,ymin=None,
    writeout_auc=True,
):
    if not (isinstance(roc_list, list)):
        roc_list = [roc_list]
    if not (isinstance(label_list, list)):
        label_list = [label_list]
    if colors is None:
        colors = color_set_list[: len(roc_list)]
    if not (isinstance(colors, list)):
        colors = [colors]
    if len(colors) < len(roc_list):
        colors *= len(roc_list)

    pt_text = rf"${pt_min} \leq p_T \leq {pt_max}\,GeV$"
    eta_text = rf"$|\eta| \leq 2.5$"

    plt.figure()
    for roc, label, color in zip(roc_list, label_list, colors):
        try:
            fpr, tpr, area = roc
        except ValueError as e:
            from sklearn.metrics import (
                auc,
            )  # for some reason it could not find auc without another import, but I do not see why.

            fpr, tpr = roc
            index = np.unique(fpr, return_index=True)[1]
            fpr = np.asarray([fpr[i] for i in sorted(index)])
            tpr = np.asarray([tpr[i] for i in sorted(index)])
            area = auc(fpr, tpr)
        plt.plot(
            tpr,
            fpr,
            label=(
                f"{label}" + rf"(AUC${{\approx}}${np.round(area, 3)})"
                if writeout_auc
                else f"{label}"
            ),
            color=color,
        )
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.yscale("log")
    plt.xlim(xmin, 1)
    # plt.ylim(2 * 1e-4, 1)
    plt.ylim(1e-5, 1)
    plt.grid(which="minor", alpha=0.85)
    plt.grid(which="major", alpha=0.95, color="black")
    title = ""
    if dataset_label:
        title += f"{dataset_label} jets \n"
    if pt_min and pt_max:
        title += f"{pt_text}, {eta_text}"
    plt.legend(
        title=title,
        loc="best",
        alignment="left",
    )
    hep.cms.label(l_label, rlabel=r_label, com=13)

    print("saving to:\t", output_path)
    plt.savefig(output_path)
    plt.close()
