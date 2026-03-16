import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import pairwise_distances, nan_euclidean_distances
from sklearn.manifold import TSNE
from matplotlib.ticker import NullFormatter
import matplotlib_inline
import matplotlib.pyplot as plt


def plot_TSNE(z_df:pd.DataFrame,varnames:list,figdict:dict,p_choices:list=[3,10,25,35,45]):
    """""
    Creates TSNE-plot of a dataset with missing values (given by NaN). This is achieved by 
    precomputing the pairwise distances based on the pairwise available dimensions. This function 
    compares the TSNE plot based on pairwise cosine dissimilarity as well as pairwise nan_euclidean distance. 
    varnames: Names of input features in the centered dataframe z_df, which should be considered
    p_choices: a fee  values of the hyperparameter perplexity to explore
    figdict: a dictionary with the user preferred figure size, font size, marker shape and sizes
    """""
    mask_nan=z_df[varnames].values
    mask_nan[z_df[varnames].isnull()]=0
    pd_train_1=pairwise_distances(mask_nan, metric='cosine')
    pd_train_2=nan_euclidean_distances(z_df[varnames].values,z_df[varnames].values)
    ncomp=3
    fs, ms, marker,s=figdict['fontsize'], figdict['markersize'], figdict['marker'], figdict['markersize']
    fig_eda1, ax_eda1=plt.subplots(2,len(p_choices), figsize=figdict['figsize'], layout='constrained')
    for idx in range(0,len(p_choices)):
        pd_embedded=TSNE(n_components=ncomp,learning_rate='auto',metric='precomputed',init='random', 
                     perplexity=p_choices[idx]).fit_transform(pd_train_1)
        ax_eda1[0,idx].scatter(pd_embedded[:, 0], pd_embedded[:, 1], s=s, marker=marker)
        pd_embedded=TSNE(n_components=ncomp,learning_rate='auto',metric='precomputed',init='random', 
                     perplexity=p_choices[idx]).fit_transform(pd_train_2)
        ax_eda1[1,idx].scatter(pd_embedded[:, 0], pd_embedded[:, 1], s=s, marker=marker)
        ax_eda1[0,idx].set_title('Perplexity=%d'%p_choices[idx], fontsize=fs-1)
        if idx==0:
            ax_eda1[0,idx].set_ylabel('using pairwise squared Euclidean distance', fontsize=fs)
            ax_eda1[1,idx].set_ylabel('using pairwise Cosine dissimilarity', fontsize=fs)
    fig_eda1.suptitle('TSNE-plot of data used for clustering ', fontsize=fs+1)