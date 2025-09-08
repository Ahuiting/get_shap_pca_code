# Author: Huiting Xu
from multiprocessing import Pool
import os
import keras
import numpy as np
import shap
import tensorflow as tf
from matplotlib import pyplot as plt

#############################################
from pg_gan.discriminator import OnePopModel


def plot_DEEP_SHAP_value(lf: np.array, y: np.array,
                         keras_shap_model: tf.keras.Model, folder: str,
                         sample_name: str):
    """
    plot DEEP SHAP value and absolute SHAP value and force plots for real and generated data
    :param lf: last layer values of the model (learned features)
    :param keras_shap_model: one layer model for calculating shap value
    :param folder: path to the output
    :param sample_name: prefix name of sample
    """
    # check if the folder exits
    os.makedirs(folder, exist_ok=True)

    # explain the model
    explainer = shap.DeepExplainer(keras_shap_model, lf)
    print(lf.shape)
    # shap value

    shap_values = explainer(lf).values[:, :, 0]

    shap.summary_plot(shap_values,
                      max_display=len(shap_values),
                      sort=True,
                      show=False)
    plt.savefig(f'{folder}/{sample_name}_deep_shap_value.png')
    plt.close()

    # absolute shap value
    absolute_shap_values = np.abs(shap_values)
    shap.summary_plot(absolute_shap_values,
                      max_display=len(absolute_shap_values))
    plt.savefig(f'{folder}/{sample_name}_deep_abs_shap_value.png')
    plt.close()

    np.save(f'{folder}/{sample_name}_deep_shap_values.npy', shap_values)

    # bar_plot
    #shap.plots.bar(shap_values)
    #plt.savefig(f'{folder}/{sample_name}_mean_abs_shap_bar.png')
    #plt.close()

    force_plot = shap.force_plot(explainer.expected_value.numpy(), shap_values,
                                 lf)
    shap.save_html(f'{folder}/{sample_name}_deep_forceplot.html', force_plot)
    plt.close()

    # real
    real_force_plot = shap.force_plot(explainer.expected_value.numpy(),
                                      shap_values[y == 1], lf[y == 1])
    shap.save_html(f'{folder}/{sample_name}_deep_forceplot_real.html',
                   real_force_plot)
    plt.close()

    # fake
    fake_force_plot = shap.force_plot(explainer.expected_value.numpy(),
                                      shap_values[y == 0], lf[y == 0])
    shap.save_html(f'{folder}/{sample_name}_deep_forceplot_fake.html',
                   fake_force_plot)
    plt.close()


def plot_Permutation_SHAP_value(lf: np.array, y: np.array,
                                keras_shap_model: tf.keras.Model, folder: str,
                                sample_name: str):
    """
    plot permutation SHAP value and absolute SHAP value
    :param lf: last layer values of the model (learned features)
    :param keras_shap_model: model for calculating shap value
    :param folder: path to the output
    :param sample_name: prefix name of sample
    """
    # check if the folder exits
    if not os.path.exists(folder):
        # Create the folder
        os.makedirs(folder)

    explainer = shap.Explainer(keras_shap_model, lf)
    # shap value
    shap_values = explainer(lf)

    # shap.plots.bar(shap_values)
    # plt.savefig(f'{folder}/{sample_name}_mean_abs_shap_bar.png')
    # plt.close()

    # real and generated
    shap.summary_plot(shap_values,
                      max_display=len(shap_values),
                      sort=True,
                      show=False)
    plt.savefig(f'{folder}/{sample_name}_permutation_shap_value.png')
    plt.close()

    # real
    shap.summary_plot(shap_values[y == 1],
                      max_display=len(shap_values),
                      show=False)
    plt.savefig(f'{folder}/{sample_name}_permutation_shap_value_real.png')
    plt.close()

    # generated
    shap.summary_plot(shap_values.values[y == 0],
                      max_display=len(shap_values),
                      show=False)
    plt.savefig(f'{folder}/{sample_name}_permutation_shap_value_generated.png')
    plt.close()

    # absolute shap value
    absolute_shap_values = np.abs(shap_values.values)
    shap.summary_plot(absolute_shap_values,
                      max_display=len(absolute_shap_values),
                      show=False)
    plt.savefig(f'{folder}/{sample_name}_permutation_abs_shap_value.png')
    plt.close()

    np.save(f'{folder}/{sample_name}_permutation_shap_values.npy',
            shap_values.values)


def extract_last_layer_model(model_path, sample_shape=(198, 36, 2)):
    """
    extract the last layer model from the existing keras model
    :param model_path: path to the kerasmodel
    :param sample_shape: shape of the sample
    :return: last layer model
    """
    # load dist model
    model = OnePopModel(fc_size=64)
    _ = model(keras.Input(shape=sample_shape))
    model.load_weights(model_path)

    # Build a new model with only last layer
    last_input = keras.Input(shape=(64, ))
    last_output = model.layers[-1](last_input)
    last_layer_model = keras.Model(inputs=last_input, outputs=last_output)

    print(last_layer_model.summary())
    return last_layer_model


def main(model_path, pred_lf_path, base_name, y):
    print('#######################################')
    print("model path: " + model_path)
    print("pred_lf path: " + pred_lf_path)

    lf_model = extract_last_layer_model(model_path)
    pred_lf = np.load(pred_lf_path)
    # Permutation
    plot_Permutation_SHAP_value(pred_lf["lf"], y, lf_model, 'shap', base_name)

    # Deep
    idx0 = np.random.choice(np.where(y == 0)[0], 5000, replace=False)
    idx1 = np.random.choice(np.where(y == 1)[0], 5000, replace=False)
    final_idx = np.r_[idx0, idx1]
    plot_DEEP_SHAP_value(pred_lf["lf"][final_idx], y[final_idx], lf_model,
                         'shap', base_name)


if __name__ == "__main__":
    folder = "keras_models"
    y = np.load("data/dataset-CEU/y.npy")
    # test
    #model_path="/ceph/ibmi/mcpg/hxu/keras_models/disc_0.keras"
    #pred_lf_path="/ceph/ibmi/mcpg/hxu/data/dataset-CEU/computed/disc_0_preds_lf.npz"
    #main(model_path,pred_lf_path,'tt',y)

    taskargs = []
    for f in os.listdir(folder):
        if f.endswith(".keras"):
            model_path = os.path.join(folder, f)
            base_name = os.path.splitext(f)[0]
            pred_lf_path = "data/dataset-CEU/computed/" + base_name + "_preds_lf.npz"
            taskargs.append((model_path, pred_lf_path, base_name, y))

    # run with starmap
    with Pool(processes=4) as pool:
        pool.starmap(main, taskargs)
        print('done')
