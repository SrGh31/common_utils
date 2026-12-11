## Contains some scripts for data cleaning and constructing PCA and TSNE projections of dataset containing nans.
### For PCA, use EVD.py file
  * Use EVD_PCA() on centered data X to get sorted eigenvector, eigenvalues. For X with NaNs PSD of covariance matrix ensured through the nearest covariance approximation trick or inversion (pinv)
  * Use EVD_PCA_loadings(eig_vals:np.ndarray, eig_vecs:np.ndarray, varnames:list) to extract PCA loadings
  * Use masked_pca_transform(pca_model:dict, X_missing:np.ndarray, nPC:int=3) to transform the incomplete dataset X along the approximated Covariance matrix based PCs
  ### Plotting:
  * Plot PCA loadings: plot_EVD_loadings()
  * PC components vs % variance explained: plot_evd_exp_percent()
    * 
### For TSNE, use partial_data_TSNE.py file (based on sklearn.manifold.TSNE)
* To plot TSNE projection use plot_TSNE(z_df:pd.DataFrame,varnames:list,figdict:dict,p_choices:list=[3,10,25,35,45]), where p_choices is a list of the perplexity of your choice. To counter missing values pairwise distances between the samples in incomplete data X, based on available dimensions are computed. It produces TSNE plots based on pairwise NaN Euclidean distance and pairwise cosine distances, and across the given set of perplexity to try. 
