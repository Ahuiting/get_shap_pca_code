# Author: Huiting Xu
from multiprocessing import Pool
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from adjustText import adjust_text


def plot_pca_scatter(ax,
                     lf_pca,
                     preds,
                     title,
                     xlim=None,
                     ylim=None,
                     xlabel=None,
                     ylabel=None):
    """
    Plots a PCA scatter plot on the provided axis.
    Parameters:
    - ax: Matplotlib axis to plot on.
    - lf_pca: learned features.
    - preds: Probability values for coloring the scatter plot.
    - title: Title of the plot.
    - xlim: Tuple (min, max) for x-axis limits.
    - ylim: Tuple (min, max) for y-axis limits.
    - xlabel: Label for x-axis.
    - ylabel: Label for y-axis.
    """
    scatter = ax.scatter(lf_pca[:, 0],
                         lf_pca[:, 1],
                         c=preds,
                         cmap='viridis',
                         alpha=0.5,
                         s=10,
                         vmin=0,
                         vmax=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    plt.colorbar(scatter, ax=ax, label='Probability')
    return scatter


def plot_pca_scatter_real_simulated(lf_pca, preds, xlabel, ylabel, folder,
                                    name, y):
    """
    Plots a PCA scatter plot on the provided axis.
    Parameters:
    - lf_pca: learned features.
    - preds: Probability values for coloring the scatter plot.
    - xlabel: Label for x-axis.
    - ylabel: Label for y-axis.
    - folder: path
    - name: output name
    - y: labels
    """
    # Set axis limits
    x_min, x_max = lf_pca[:, 0].min(), lf_pca[:, 0].max()
    y_min, y_max = lf_pca[:, 1].min(), lf_pca[:, 1].max()

    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))

    # Plot real PCA scatter
    plot_pca_scatter(ax=axes[0],
                     lf_pca=lf_pca[y == 1],
                     preds=preds[y == 1],
                     title='PCA Plot for real data Colored by Probability',
                     xlim=(x_min, x_max),
                     ylim=(y_min, y_max),
                     xlabel=xlabel,
                     ylabel=ylabel)

    # Plot SIM PCA scatter
    plot_pca_scatter(
        ax=axes[1],
        lf_pca=lf_pca[y == 0],
        preds=preds[y == 0],
        title='PCA Plot for generated data Colored by Probability',
        xlim=(x_min, x_max),
        ylim=(y_min, y_max),
        xlabel=xlabel,
        ylabel=ylabel)

    plt.tight_layout()
    plt.savefig(f'{folder}/{name}_PCA_scatter_plots.png')
    plt.close()


def plot_feature_contributions(components, folder, name, shap_values=None):
    """
    Plots a bar chart of feature contributions to the first principal component.
    Parameters:
    - components: PCA components (numpy array).
    - folder: path
    - name: output name
    - shap_values: (Optional) SHAP values for coloring the bars.
    """
    components_df = pd.DataFrame({
        'Feature': [f"Feature_{i}" for i in range(len(components))],
        'PC1':
        components[:, 0],
        'PC2':
        components[:, 1]
    })
    components_df['abs_PC1'] = components_df['PC1'].abs()

    fig, ax = plt.subplots(figsize=(25, 12))

    if shap_values is not None:
        # Assuming shap_values correspond to features
        components_df['SHAP'] = shap_values
        cmap = plt.get_cmap('Blues')
        norm = plt.Normalize(components_df['SHAP'].min(),
                             components_df['SHAP'].max())
        colors = cmap(norm(components_df['SHAP']))
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        ax.figure.colorbar(sm,
                           ax=ax,
                           orientation='vertical',
                           label='mean abs SHAP Value')
    else:
        colors = '#7BC8F6'  # Default color
    components_df.sort_values(by='abs_PC1', ascending=False, inplace=True)
    sorted_indices = components_df['abs_PC1'].sort_values(
        ascending=False).index
    ax.bar(components_df['Feature'],
           components_df['PC1'],
           color=colors[sorted_indices])
    ax.set_title('Feature Contributions to PC1')
    ax.set_xlabel('Features')
    ax.set_ylabel('Contribution')
    ax.tick_params(axis='x', rotation=90)
    plt.tight_layout()
    plt.savefig(f'{folder}/{name}_Feature_contributions.png')
    plt.close()


def biplot(lf_pca, components, xlabel, ylabel, folder, name):
    """
    Plots a biplot of the PCA components.
    Parameters:
    - lf_pca: learned features.
    - components: PCA components.
    - xlabel: Label for x-axis.
    - ylabel: Label for y-axis.
    - folder: path
    - name: output name
    """
    pc1 = lf_pca[:, 0]
    pc2 = lf_pca[:, 1]
    indices = np.where((np.abs(components[:, 0]).flatten()) >= 0.1)[0]

    # scale PCA transformation to 0 ana 1
    scalex = 1.0 / (pc1.max() - pc1.min())
    scaley = 1.0 / (pc2.max() - pc2.min())

    plt.figure(figsize=(10, 7))
    text_list = []
    plt.scatter(pc1 * scalex, pc2 * scaley, c='grey', alpha=0.5)
    for i in indices:
        plt.arrow(0,
                  0,
                  components[i, 0],
                  components[i, 1],
                  color='red',
                  alpha=0.5)
        text_list.append(
            plt.text(components[i, 0],
                     components[i, 1],
                     f'Feature_{i}',
                     color='red',
                     ha='center',
                     va='center',
                     size=10))

    adjust_text(text_list, expand=(0.8, 0.5))
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # Auto-adjust limits with some margin
    plt.xlim(components[:, 0].min() - 0.1, components[:, 0].max() + 0.1)
    plt.ylim(components[:, 1].min() - 0.1, components[:, 1].max() + 0.1)
    plt.grid()
    plt.title('PCA Biplot')
    plt.savefig(f'{folder}/{name}_biplot.png')
    plt.close()


def main(preds_lf_path, shap_path, base_name):
    """
    Main function to plot PCA scatter and biplot.
    Parameters:
    - preds_lf_path: path to learned features.
    - shap_path: path to SHAP values.
    - base_name: output name
    """
    # Load data
    preds_lf = np.load(preds_lf_path)
    shap_values = np.load(shap_path)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0).reshape(-1)

    # Perform PCA
    pca = PCA(n_components=2)
    preds = preds_lf['preds']
    lf_pca = pca.fit_transform(preds_lf['lf'])
    components = pca.components_.T
    # explained_variance_ratio
    explained_variance_ratio = pca.explained_variance_ratio_

    xlabel = f'PC1 ({explained_variance_ratio[0] * 100:.2f}%)'
    ylabel = f'PC2 ({explained_variance_ratio[1] * 100:.2f}%)'

    folder = "pca"
    if not os.path.exists(folder):
        # Create the folder
        os.makedirs(folder)

    # real and generated PCA scatter plots
    plot_pca_scatter_real_simulated(lf_pca, preds, xlabel, ylabel, folder,
                                    base_name)

    # Plot feature contributions
    plot_feature_contributions(components,
                               folder,
                               base_name,
                               shap_values=mean_abs_shap)

    # biplot
    biplot(lf_pca, components, xlabel, ylabel, folder, base_name)


if __name__ == '__main__':
    y = np.load("data/dataset-CEU/y.npy")
    # test
    #preds_lf_path="/ceph/ibmi/mcpg/hxu/data/dataset-CEU/computed/disc_0_preds_lf.npz"
    #shap_path="/ceph/ibmi/mcpg/hxu/shap/disc_0_shap_values.npy"
    #main(preds_lf_path,shap_path,base_name)

    folder = "./shap"
    taskargs = []
    for f in os.listdir(folder):
        if f.endswith("_permutation_shap_values.npy"):
            base_name = f.split("_permutation_shap_values.npy")[0]
            print(base_name)
            pred_lf_path = "data/dataset-CEU/computed/" + base_name + "_preds_lf.npz"
            shap_path = f
            taskargs.append((pred_lf_path, shap_path, base_name))

    # run with starmap
    with Pool(processes=4) as pool:
        pool.starmap(main, taskargs)
        print('done')
