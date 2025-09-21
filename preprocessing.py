import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split 

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def load_and_preprocess():
    data_set=pd.read_csv("data.csv")

    # basic dataset info
    print(data_set.shape)

    # Pretty print columns (Index)
    print("\nColumn names:")
    print(", ".join(data_set.columns))

    print("Null values:")
    print(data_set.isnull().sum())

    # Pretty print non-numeric columns (list)
    print("\nNon-numeric columns:")
    print(", ".join(data_set.select_dtypes(exclude=np.number).columns.tolist()))

    # Pretty print dtypes (Series)
    print("\nData types:")
    for col, dtype in data_set.dtypes.items():
        print(f" - {col}: {dtype}")

    x=data_set.iloc[:,:-1]
    y=data_set.iloc[:,-1].values
    all_columns=x.columns
    # print(all_columns)

    # some modifications to adjust categroical data

    #making a variable for all the columns that need to be modified 
    Categorical_data=['Gender','family_history_with_overweight','FAVC','CAEC','SMOKE','SCC','CALC','MTRANS']

    #applyiing onehotencoder on columns that needs to be changes into numbers for independent variables (x)

    xtransforming=ColumnTransformer(transformers=[('encoder',OneHotEncoder(),[0,4,5,8,9,11,14,15])],remainder='passthrough')
    print("\nColumnTransformer type:")
    print(type(xtransforming))

    x=np.array(xtransforming.fit_transform(x))
    # print(x)

    column_name = xtransforming.get_feature_names_out()
    print("\nEncoded column names:")
    for col in column_name:
        print(f" - {col}")

    # coding the data for the dependent variable y LabelEncoding 

    ytransforming=LabelEncoder()
    y=ytransforming.fit_transform(y)
    print("Classes used in classifiers: ", ytransforming.classes_)
    # print(y.reshape(len(y),1))

    #splitting data into training and test sets 

    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2, random_state=94469)
    # print(type(x_train))

    #splitting the data gives us a numpy array but we want to keep it a data frame to be able to go through fearure scalling then now we are converting it
    # columns_names=x_train.columns   #xxxxx this will not work because x_train is a dataframe so dataframes dont have .columns
    # print(columns_names)

    x_train=pd.DataFrame(x_train,columns=column_name)
    x_test=pd.DataFrame(x_test,columns=column_name)
    y_train=pd.DataFrame(y_train)
    y_test=pd.DataFrame(y_test)

    print("=========================================","\n")
    print("============= Dataset Shapes ============","\n")
    print("=========================================","\n")
    print(f"Original dataset shape   : {data_set.shape}")
    print(f"Encoded data shape       : {x.shape}")
    print(f"Training features shape  : {x_train.shape}")
    print(f"Testing features shape   : {x_test.shape}")
    print(f"Training labels shape    : {y_train.shape}")
    print(f"Testing labels shape     : {y_test.shape}")
    print("=========================================","\n")

    #applying feature scalling 
    column_tobe_transformed=[column for column in column_name if column.startswith("remainder__")]

    scalling=StandardScaler()
    x_train[column_tobe_transformed]=scalling.fit_transform(x_train[column_tobe_transformed])
    x_test[column_tobe_transformed]=scalling.transform(x_test[column_tobe_transformed])

    pd.DataFrame(x_train).to_csv('x_train.csv',index=False,float_format='%.2f')

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #               Data Visualisation
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


    # Plot histogram for dataset with unaltered columns
    num_cols = len(data_set.columns)
    cols = 4
    rows = (num_cols + cols - 1) // cols

    plt.figure(figsize=(cols * 4, rows * 3)) 
    plt.suptitle("Unaltered Data Set", fontsize=16)

    for i, col in enumerate(data_set.columns):
        plt.subplot(rows, cols, i + 1)
        plt.hist(data_set[col], bins=12, color='green', edgecolor='black')
        plt.xlabel(col, fontsize=8)
        plt.ylabel("Occurrences", fontsize=8)
        plt.xticks(rotation=45) 

    plt.tight_layout(rect=[0, 0, 1, 0.96]) 
    

    # Plot histogram for all the columns to be transformed

    plt.figure(figsize=(15, 10))
    for i, col in enumerate(column_tobe_transformed):
        plt.subplot(2, 4, i + 1)
        plt.hist(x_train[col], bins=10, color='steelblue', edgecolor='black')
        plt.title(f"Occurences of {col}")
        plt.xlabel(col)
        plt.ylabel("No. of Occurences")
    plt.tight_layout()


    return x_train,x_test,y_train,y_test,column_name
