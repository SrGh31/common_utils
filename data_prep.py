##########################################################################################
# Autor: dr Sreejita Ghosh
# date of initial upload: 03 feb 2026
##########################################################################################
import numpy as np
import pandas as pd
import os
import sys
from numpy.linalg import norm
from collections import Counter
import miceforest as mf
import warnings
warnings.filterwarnings('ignore')


def filter_missing(df:pd.DataFrame,thresh:float=36.0)->(list, pd.core.series.Series):
    """
    df : Pandas DataFrame with possible missing values
    thresh: Filters out variables based on this minimum percentage of available information.
    """
    avail_percent=df[df.columns].isnull().sum()/df.shape[0]*100
    for igterm in ['subset', 'Unnamed: 0']:
        if igterm in df:
            avail_percent.drop(labels=[igterm], inplace=True)
    return list(avail_percent[avail_percent<=thresh].keys()), avail_percent

def find_singular(df:pd.DataFrame, thresh:0.95)-> list:
    singular=[]
    for term in df.columns:
        t=df[term].loc[~df[term].isnull()].value_counts(normalize=True)
        if any(t>=thresh):
            singular.append(term)
    return list(singular)
    
def extract_predefined_type(predefined_dict:dict, df:pd.DataFrame)->list:
    
    predefined=list([])
    if 'whole_terms' in predefined_dict:
        predefined1=list(predefined_dict['whole_terms'])
        predefined=[*predefined, *predefined1]
    if 'partial_terms' in predefined_dict:
        pat_term=predefined_dict['partial_terms']
        if len(pat_term)==1:
            predefined2=df.columns[df.columns.str.startswith(pat_term[0], na=False)].to_list()
        else:
            predefined2=list([])
            for term in pat_term:
                predefined2=predefined2+df.columns[df.columns.str.startswith(term, na=False)].to_list()
        predefined=[*predefined, *predefined2]
    return predefined
    
def feature_category(df:pd.DataFrame, name_cat_dict:dict, thresh: float=35.0)->dict:
    """
    Grouping features based on whether they are continuous numerical, categorical, or binary, 
    or a singular /unary valued. Also separates out the label variables into a separate df. 
    Returns:
    Feature category into including labels df in a dict
    """
    subset_str=name_cat_dict['split_name']
    avail_vars, naninfo=filter_missing(df.loc[df['subset']==subset_str], thresh)
    labels_df=df[name_cat_dict['labels']].copy()
    singular=find_singular(df[avail_vars])
    excluding_labs=set(avail_vars)-set(name_cat_dict['labels'])
    if 'exclude_others' in name_cat_dict:
        exclude_others=name_cat_dict['exclude_others']
        excl_vars=df.columns[df.columns.str.contains('|'.join(exclude_others), na=False)].to_list()
    else:
        excl_vars=['']
    excluding_labels_times=list(set(excluding_labs)-set(excl_vars))
    df_ex_sin=df[list(set(excluding_labels_times)-set(singular))].copy()
    if 'binary' in name_cat_dict:
        predefined_binary=extract_predefined_type(name_cat_dict['binary'], df_ex_sin) 
    else:
        predefined_binary=list([])
    undefined_vars=list(set(df_ex_sin.columns.to_list())- set(predefined_binary))
    other_binary=list(df_ex_sin[undefined_vars].columns[
        (df_ex_sin[undefined_vars].isin([0,1,np.nan]).all()) |
        (df_ex_sin[undefined_vars].isin([-1,1,np.nan]).all()) |
        (df_ex_sin[undefined_vars].isin([1,2,np.nan]).all())])
    all_binary=list(set(predefined_binary)-set(singular))
    if name_cat_dict['add_more_vars']==1:
        all_binary=all_binary+other_binary#
    df_ex_bin=df_ex_sin[list(set(df_ex_sin.columns.to_list())-set(all_binary))].copy()
    if 'categorical' in name_cat_dict:
        predefined_categorical=extract_predefined_type(name_cat_dict['categorical'], df_ex_bin) 
    else:
        predefined_categorical=list([])
    all_categorical=list(set(predefined_categorical)-set(singular))
    if name_cat_dict['add_more_vars']==1:
        all_categorical=all_categorical+df_ex_bin.columns[
    (df_ex_bin.nunique()>2)& (df_ex_bin.nunique()<8) & (~df_ex_bin.isnull().any())].to_list()
    df_ex_cat=df_ex_bin[list(set(df_ex_bin.columns.to_list())-set(all_categorical))].copy()
    if 'numerical' in name_cat_dict:
        predefined_con=extract_predefined_type(name_cat_dict['numerical'], df_ex_cat) 
    else:
        predefined_con=list([])
    all_numerical=list(set(predefined_con)-set(singular))
    if name_cat_dict['add_more_vars']==1:
        all_numerical=all_numerical+df_ex_cat.columns[(df_ex_cat.nunique()>=8) & (~df_ex_cat.isnull().any())].to_list()  
    feature_groups={'binary':all_binary, 'numerical': all_numerical, 'categorical': all_categorical, 
    'labels_df': labels_df, 'singular': singular, 'missing_percent': naninfo}
    return feature_groups

def zscore_params(df: pd.DataFrame)->(float, float, list):
    """
    If entire dataframe with all subsets (Train, Test, Val, etc) are sent then only the Train subset is used for the computation of z-score params. Else if only train subset is sent, then the whole df (which is then the train subset only) is used.
    Finds variables with single dominant (available) value (i.e., ignoring NaNs). 
.    Computes nan mean and nan std from the available dimensions of the training 
    subset of data. Returns these along with the set of variables which are at least binary. 
    """
    if 'subset' in df.columns:
        Xtrain=df.loc[(df['subset']=='Train') | (df['subset']=='S0')].copy()
    else:        
        Xtrain=df.copy()
    cols2norm=list(set(Xtrain.columns)-set(['subset']))
    mean, std=Xtrain[cols2norm].mean(axis=0, skipna=True), Xtrain[cols2norm].std(axis=0, skipna=True)    
    return mean, std, cols2norm

def zscore_transform(df:pd.DataFrame,  Xcols:list, split:list)->(dict):
    """
    From the training split of data the mean and std are extracted. 
    These are then used to perform z-score transformation on selected subset of data.
    df: Whole dataset as a Pandas DF, together with Train, Val, Test subsets
    Xcols: pre-selected set of columns by user
    split: indicates which subset of data from df needs z-score transformation
    thresh: maximim percent of missingness tolerated in an observed variable (input feature)
    Returns:
    zX: a z-score transformed Pandas DataFrame containing variables with no more than thresh percent missingness, and excluding variables with single available value.
    """
    
    mean, std, cols2norm=zscore_params(df[Xcols+['subset']])
    scaled_data={'df_mean':mean, 'df_std': std, 'cols2norm':cols2norm}
    for subset in split:
        zX=df[['subset']+Xcols].loc[df['subset']==subset].copy()
        zX[cols2norm]=(zX[cols2norm]-mean)/std
        zX.reset_index(drop=True, inplace=True)
        scaled_data['z_df_%s'%subset]=zX[cols2norm]
    return scaled_data

def df_inspect(df: pd.DataFrame, name_cat_dict:dict, thresh:float=35.0):
    feature_groups=feature_category(df, name_cat_dict, thresh)
    Xcols=feature_groups['binary']+feature_groups['categorical']+feature_groups['numerical']
    return Xcols

def Imputation(xtrain: pd.DataFrame, xval: pd.DataFrame, xtest: pd.DataFrame, feature_types:dict)->(pd.DataFrame, pd.DataFrame, pd.DataFrame):

    cols2impute, cols2consider=feature_types['cols2impute'], feature_types['cols2consider'] ############################################################################################
    # Impute the diff of lab values version of training data
    kernel_mean_match = mf.ImputationKernel(data=xtrain[cols2consider],num_datasets=1,mean_match_candidates=5)
    kernel_mean_match.mice(10)
    ztrain_imp=pd.DataFrame(data=kernel_mean_match.complete_data(), columns=cols2consider)
    #kernel.impute_new_data(new_data)
    zval_imp=kernel_mean_match.impute_new_data(xval[cols2consider]).complete_data()
    ztest_imp=kernel_mean_match.impute_new_data(xtest[cols2consider]).complete_data()
    ztrain_imp['CaseNum']=xtrain['CaseNum']
    ztest_imp['CaseNum']=xtest['CaseNum']
    zval_imp['CaseNum']=xval['CaseNum']
    key_split={'Train':xtrain, 'Val':xval, 'Test': xtest}
    value_split={'Train':ztrain_imp, 'Val':zval_imp, 'Test': ztest_imp}    
    for split in ['Train','Val','Test']:
        df_temp=key_split[split]
        for col in cols2impute:
            dict_df=dict(zip(value_split[split]['CaseNum'],value_split[split][col] ))
            df_temp[col]=value_split[split]['CaseNum'].map(dict_df)
        key_split[split]=df_temp.copy()    	        	
    ######################################################################################
    return key_split['Train'], key_split['Val'], key_split['Test']
