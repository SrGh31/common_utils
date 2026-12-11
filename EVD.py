##########################################################################################
# Autor: dr Sreejita Ghosh
# date of initial upload: 03 feb 2026
##########################################################################################
import numpy as np
import scipy as sc
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from statsmodels.stats import correlation_tools
import matplotlib_inline
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

def nancov(X_nan: np.ndarray, epsilon:float=1e-6, opt: str='invert') -> (np.ndarray):
    """
    X_nan: Numpy array containing NaN, whose covariance matrix needs to be computed. 
    Covariance matrix (Sigma) is square, symmetric matrix, and should be positive semi-definite
    (PSD), i.e., the lowest value of its eigenvalues is zero. The diagonals (Sigma[i,i]) contain
    the variance of the individual variables, i.e., Var(Xi), whereas the off-diagonals contain 
    the pairwise covariance of two variances, i.e., Cov(Xi,Xj) where i!=j. 
    However when covariance matrix is constructed from data with NaN PSD cannot be guaranteed. 
    Sigma is computed based on availability of data in every pair of features (Xi,Xj), leading
    to variation in the length of the feature pairs used for computing Cov(Xi,Xj).
    Thus to ensure PSD property of the covariance matrix, an approximate Sigma is computed based 
    on the 'original' Sigma, in nearPSD().
    Returns:
    approx_Sigma : a square, symmetric matrix of dimension [n_vars, n_vars] that satisfies PSD.
    """
    mu_x,var_x=np.nanmean(X_nan,0), np.nanvar(X_nan,0)
    Sigma=np.zeros((np.shape(X_nan)[1],np.shape(X_nan)[1]))
    for jdx in range(0,Sigma.shape[0]):
        Sigma[jdx,jdx]=var_x[jdx]
        for idx in range(0, Sigma.shape[1]):
            if jdx!=idx:
                fac1,fac2=(X_nan[:,idx]-mu_x[idx]), (X_nan[:,jdx]-mu_x[jdx])
                Sigma[jdx,idx]=np.nansum((fac1*fac2)/np.sqrt(np.sum(~np.isnan(fac1))*np.sum(~np.isnan(fac2))))
    approx_Sigma=ensurePSD(Sigma, epsilon, opt)
    return approx_Sigma
    
def nearPSD(X:np.ndarray, epsilon:float =1e-6, opt:str='invert') -> (np.ndarray):
    """
    X: A square symmetric matrix which needs to be PSD. 
    This is done in either of the three strategies mentioned below, based on 'opt':
        'cov_nearest': based on Hastie-Tibshirani strategy of computing nearest covariance
        'invert': using Penrose-Moore approximation of matrix inverse; thus approximate X is 
        approximated inverse of the approximated inverse of original X. Hermitian is set to True
        so as to ensure that resulting matrix have real values only. This is the default.
        'crude'/ None: a crude method of pushing the negative eigenvalues of X to zero and 
        reconstructing an approximate X from the 'adjusted' eigenvalues.
    Returns:
    PSD_X: An approximate of X which satisfies PSD.
    """
    if opt=='cov_nearest': 
        PSD_X=correlation_tools.cov_nearest(X, method='nearest', threshold=epsilon, n_fact=100, return_all=False)
    elif opt=='invert': 
        PSD_X=np.linalg.pinv(np.linalg.pinv(X, hermitian=True, rcond=epsilon), hermitian=True, rcond=epsilon)
    else: 
        eigval,eigvec=np.linalg.eigh(X)
#        eigval[np.abs(eigval)<1e-8]=1e-8
        eigval[eigval<epsilon]=epsilon
        PSD_X=eigvec*eigval*eigvec.T
    return PSD_X

def ensurePSD(X:np.ndarray, epsilon:float=1e-6,opt:str='invert')->(np.ndarray):
    """
    Computes the normalized eigenvalues of X and checks for negative values. 
    If negative values are very small, i.e., almost near zero (epsilon), then 
    these are simply replaced by the threshold in nearPSD, via 'crude' option, and
    an approximate X is constructed which satisfied positive semi-definiteness (PSD) property. 
    Otherwise, approximate X is computed from nearPSD() with through the other options. 
    X: A square symmetric matrix.
    
    Returns:
    approx_X: a matrix with same dimensionality as X, but one that satisfies PSD>
    """
    eigvals, eig_vecs=np.linalg.eigh(X)  
  #  print('Eigvals:', np.any(eigvals<0), eigvals[:5])
    #eigvals=np.linalg.eigvals(X)
    normed_eigvals=eigvals/np.linalg.norm(eigvals)
 #   normed_eigvals=eigvals/np.nansum(eigvals)
    if np.sum(normed_eigvals<0)>0: # checks if X is PSD already 
        if (np.min(normed_eigvals)<0) & (np.min(normed_eigvals)>-(epsilon)):
            approx_X=nearPSD(X,epsilon,'crude')
        else:
            approx_X=nearPSD(X, epsilon,opt)
    else: # when X already satisfies PSD
        approx_X=X.copy()
    return approx_X

def eigenvaluedecomp(X, epsilon=1e-6, opt='invert')->(np.ndarray, np.ndarray):
    """
    X : numpy array or panda DataFrame containing NaN whose Eigenvalue decomposition (EVD)
    is required. 
    As presence of NaN in X could lead to the covariance matrix of A to not be positive
    semi-definite (PSD), i.e., some of the eigenvalues could be negative. This is because 
    the covariance matrix is computed based on the pairwise observed data in any two set of
    variables. Hence to ensure that the covariance matrix on which the final EVD will be
    computed, is PSD, an approximate covariance matrix needs to be computed based on the 
    original non-PSD one. 
    opt: The approximate covariance matrix which is PSD is computed based on this. 
    Returns:
    This function returns a 1D vector which is eigenvalues, and a matrix which contains the eigen vectors.
    """
    if isinstance(X, pd.DataFrame):
        covmat=ensurePSD(X.cov().values, epsilon, opt)
        mean=X.mean(skipna=True).values
    else:
        covmat=nancov(X, epsilon, opt)
        mean=np.nanmean(X, axis=0)
    eig_vals, eig_vecs=np.linalg.eigh(covmat)     
    return eig_vals, eig_vecs, mean

def EVD_PCA(X:pd.DataFrame, epsilon=1e-6, opt='invert')-> dict:
    """""
    Args
    X: centered data with or without NaNs.  
    epsilon: tolerance for ensurePSD() or nancov() when computing the covariance of X with NaNs
    opt: Can be 'cov_nearest' or 'invert' or something naive. Fastest is 'invert'
    Returns
    pca_model: A dict variable containing the sorted eigenvectors, (based on sorted eigenvalues)
    and the nanmean of the dataset X
    """""
    eig_vals, eig_vecs, mean=eigenvaluedecomp(X,epsilon, opt)
    normed_eig_vals=eig_vals/np.linalg.norm(eig_vals)
    ind_eig=np.argsort(normed_eig_vals)[::-1]
    sorted_eig_vals, sorted_eig_vecs=normed_eig_vals[ind_eig], eig_vecs[ind_eig,:]
    pca_model={'components':sorted_eig_vecs, 'eig_vals':sorted_eig_vals, 'mean':mean}
    return pca_model

def masked_pca_transform(pca_model:dict, X_missing:np.ndarray, nPC:int=3)-> np.ndarray:
    """""
        pca_model: Contains eigenvectors, eigenvalues, and mean as 'components', 
        'eig_vals' and 'mean'.
        X_missing: The dataset as numpy array, with missing values that is to be
        transformed 
        Returns:
        Z: the PCA transformed data as a numpy array
    """""
    W = pca_model["components"][:nPC]# Shape: (n_components, n_features)
    mean = pca_model["mean"]# Shape: (n_features,)
    n_samples,n_components  = X_missing.shape[0], W.shape[0]
    Z = np.zeros((n_samples, n_components))
    for i in range(n_samples):
        row = X_missing[i]
        valid = ~np.isnan(row)
        if not np.any(valid):
          Z[i, :] = np.nan
          continue
        # Center only valid features and slice component columns
        row_centered = row[valid] - mean[valid]
        W_valid = W[:, valid]
        # Solve W_valid.T @ z = row_centered via least squares
        z_i, _, _, _ = np.linalg.lstsq(W_valid.T, row_centered, rcond=None)
        Z[i, :] = z_i
    return Z

def EVD_PCA_loadings(eig_vals:np.ndarray, eig_vecs:np.ndarray, varnames:list):
    """""
    Computes the PC loadings and sorts the variables based on the descending
    order of the absolute value of the first N loadings, where N is half the 
    total number of original input variables.
    PC Loadings: Approximate contribution of observed variables (input features) to 
    principal components, i.e., eigen vectors sorted in descending order of the 
    explained variance. 
    varnames: Names of the original features in input space.
    """""
    #normed_eig_vals=eig_vals/np.linalg.norm(eig_vals)
    normed_eig_vals=eig_vals/np.linalg.norm(eig_vals)
    ind_eig=np.argsort(normed_eig_vals)[::-1]
    sorted_eig_vals, sorted_eig_vecs=normed_eig_vals[ind_eig], eig_vecs[ind_eig,:]
    pca_loadings=pd.DataFrame(data=sorted_eig_vecs*np.sqrt(sorted_eig_vals), index=varnames, 
              columns=['PC-'+str(x) for x in range(1,len(eig_vals)+1)])
    num_cols_to_sort_by=int(len(varnames)/2)
    cols_to_sort_by=['PC-'+str(x) for x in range(1,num_cols_to_sort_by+1)]
    sort_order=np.zeros(num_cols_to_sort_by)
    sort_order=[bool(x) for x in sort_order]
    pca_loadings.sort_values(by=cols_to_sort_by,ascending=sort_order,key=abs, inplace=True)
    print("Rows (varibles) sorted by absolute values of only first %i PCs."%num_cols_to_sort_by)
    return pca_loadings

def plot_evd_exp_percent(eig_vals: np.ndarray, figdict:dict):
    """
    Plots scree-plot or plot of percent variance explained by the sorted
     and normalized eigenvalues. Returns nothing.
    figdict: a dictionary with the user preferred figure size, font size, marker shape and sizes
    """
    sorted_eig_vals=np.sort(eig_vals/np.linalg.norm(eig_vals))[::-1]
    fs, ms, marker=figdict['fontsize'], figdict['markersize'], figdict['marker']
    f1,a1=plt.subplots(1,1,figsize=figdict['figsize'])
    # Create a scree plot to visualize the explained variance
    a1.plot(range(1, len(sorted_eig_vals) + 1), # x-axis.
         np.cumsum(sorted_eig_vals)/np.sum(sorted_eig_vals), # convert explained variance in percentage
         marker=marker,markersize=ms)
    # Add title and axis label
    a1.set_xticks(range(1, len(sorted_eig_vals) + 1))
    a1.set_xticklabels(a1.get_xticklabels(), fontsize=fs-2, rotation=90)
    a1.set_yticklabels(a1.get_yticklabels(), fontsize=fs-2)
    a1.set_title('Explained variance from EVD', fontsize=fs)
    a1.set_xlabel('Eigen vecs', fontsize=fs)
    a1.set_ylabel('Var frac. explained', fontsize=fs)
    #a1.set_ylabel('')
    a1.grid()

def plot_projection(z_df:pd.DataFrame, eig_vals:np.ndarray, eig_vecs:np.ndarray, varnames:list, figdict:dict):
    """
    Plots centered data that is projected along the first two principal components.
    figdict: a dictionary with the user preferred figure size, font size, marker shape and sizes.
    """
    normed_eig_vals=eig_vals/np.linalg.norm(eig_vals)
    ind_eig=np.argsort(normed_eig_vals)[::-1]
    sorted_eigvals, sorted_eigenvecs=normed_eig_vals[ind_eig], eig_vecs[ind_eig,:]
    v1_m = np.ma.array(z_df[varnames].values, mask=np.isnan(z_df[varnames].values))
    data_transformed = np.dot(v1_m, sorted_eigenvecs)
    fs, ms, marker=figdict['fontsize'], figdict['markersize'], figdict['marker']
    f1,a1=plt.subplots(1,1,figsize=figdict['figsize'])
    a1.scatter(data_transformed[:,0],data_transformed[:,1], s=5, marker='o')
    a1.set_title('Projection of EVD-transformed(1) data used for clustering', fontsize=fs)
    a1.set_xlabel('Along PC-1', fontsize=fs)
    a1.set_ylabel('Along PC-2', fontsize=fs)


def plot_EVD_loadings(pca_loadings,figdict:dict, max_nPC:int=15):
    """
    Plots the heatmap of the PC loadings. 
    max_nPC: Maximum number of PCs to be displayed in the heatmap.
    figdict: a dictionary with the user preferred figure size, font size, marker shape and sizes.
    """
    fs, figsize=figdict['fontsize'], figdict['figsize']
    center, cmap=0, figdict['cmap']
    figPCA, axPCA=plt.subplots(1,1, figsize=(figsize[0],figsize[1]), constrained_layout=True)
   # pca_loadings.sort_values(by=cols_to_sort_by,ascending=sort_order,key=abs, inplace=True)
    sns.heatmap(pca_loadings[['PC-'+str(x) for x in range(1,max_nPC+1)]], ax=axPCA, 
            xticklabels=pca_loadings.columns[:max_nPC], 
            yticklabels=pca_loadings.index, cmap=cmap, center=center, annot=False)
    ymin, ymax = axPCA.get_ylim()
    print(pca_loadings.shape, ymin, ymax)    
    axPCA.tick_params(axis='x',top=True, bottom=False, labeltop=True, labelbottom=False)
    axPCA.set_xticks(np.arange(max_nPC)+0.5, labels=pca_loadings.columns[:max_nPC], rotation=90, fontsize=fs)
    axPCA.set_yticklabels(axPCA.get_yticklabels(),fontsize=fs-2, va='center')
    figPCA.suptitle('Loadings of first %i PCs (normalized Eigenvalues)'%max_nPC, fontsize=fs)
