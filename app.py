from distutils.log import debug
from fileinput import filename
from flask import *  
import os
import pandas
import numpy as np
from flask_session import Session
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
from plotly.offline import plot
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns
import base64
from io import StringIO




app = Flask(__name__)
app.secret_key = "N3sh"
app.config['SESSION_TYPE'] = 'filesystem' 
Session(app)

 



@app.route('/')  
def main(): 
    return render_template("index.html")



@app.route('/features')
def features():
    df = session["df"]
    return render_template("features.html", columns=df.columns.values[1:])


@app.route('/upload', methods = ['POST'])
def upload():
    if request.method == 'POST':
        f = request.files['file']
        df = pandas.read_csv(f)
        df = qualitative_features(df)
        session["df"] = df
        return redirect('/features')
    

@app.route('/confusion_matrix')
def confusionMatrix():
     data = session["selected_data"]
     print("Inside Confsion Matrix")
     print(data)
     X = data.iloc[:, 1:].values
     y = data.iloc[:, 0].values
    #  print(X)
    #  print(y)
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    #  print(y_train)
     gnb = GaussianNB()
     session["gnb"] = gnb
     gnb.fit(X_train, y_train)
     y_pred = gnb.predict(X_test)
     print(gnb.predict_proba(X_test))
     print(y_pred)
     accuracy = np.mean(y_pred == y_test)
     print(accuracy)
     unique_classes = data.iloc[:, 0].unique()

     fig, ax = plt.subplots()

     cm = confusion_matrix(y_test, y_pred )#labels = unique_classes)
     heatmap = ConfusionMatrixDisplay(cm, display_labels=unique_classes)  
     heatmap.plot(ax=ax) 

    
     fig.savefig("Confusion_Matrix.png")
     with open('Confusion_Matrix.png', 'rb') as f:
          image_data = f.read()

  # Encode the contents of the image
     encoded_image_data = base64.b64encode(image_data).decode()
     predict={"enc": encoded_image_data}
  # Decode the encoded contents of the image
     return render_template("conf.html", **predict)

@app.route('/predict', methods = ['GET', 'POST'])
def predict():
    selected_columns = session["selected"][1:]
    y = ", ".join(selected_columns)
    op = None
    if request.method == 'POST':
        input_x = request.form["predict"]
        input_x = pandas.read_csv(StringIO(input_x), header=None)
        gnb = session["gnb"]
        print(input_x)
        print(input_x.shape)
        op = gnb.predict_proba(input_x)
    return render_template("predict.html", selected_columns = y, op = op)



     

     
     
     




@app.route('/box_plots')
def box_plots():
     df = session["selected_data"]
     box_plots = []
     for column in df:
             fig = px.box(df, y=column, title=f'Box Plot for {column}')
             box_plots.append(fig.to_html(full_html=False, default_height=400))
     return render_template('box_plots.html', box_plots=box_plots)

  
@app.route('/success', methods = ['POST', 'GET'])  
def success():  
    
        # if 'file' in request
        # f = request.files['file']
        # f.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))  
        # df = pandas.read_csv(f)
        # session["df"] = df
        data = session["df"]
        data = qualitative_features(data)
        selected_features = request.form.getlist('selected_features')
        session["selected"] = selected_features
        selected_features.insert(0, data.columns[0])
        # print(selected_features)
        # print(data[selected_features])
        df = data[selected_features]
        
        
        session["selected_data"] = df
        # df.plot(kind='box')
        # plt.title('Box Plots for Selected Columns')
        # plt.ylabel('Values')
        # plt.show()
        m = df.select_dtypes(include=np.number).describe().to_html()
        s = df.select_dtypes(include=np.number).skew().to_frame().to_html()
        k = df.select_dtypes(include=np.number).kurt().to_frame().to_html()
        cov = df.select_dtypes(include=np.number).cov().to_html()
        corr = df.select_dtypes(include=np.number).corr().to_html()
        
        # grouped_data = df.groupby(df.columns[0]).count().to_html()
        # grouped_mean = df.groupby(df.columns[0]).mean().to_html()
        
        numerical_columns = df.select_dtypes(include=[np.number]).columns
        # print(numerical_columns)
        # print(df[numerical_columns])
        
        grouped_skew = df.groupby(df.columns[0])[numerical_columns].apply(lambda x: x.skew()).to_html()
        grouped_kurt = df.groupby(df.columns[0])[numerical_columns].apply(lambda x: x.kurt()).to_html()

        grouped_stats = df.groupby(df.columns[0])[numerical_columns].describe().to_html()
        
        
        grouped_cov = df.groupby(df.columns[0])[numerical_columns].cov().to_html()
        grouped_corr = df.groupby(df.columns[0])[numerical_columns].corr().to_html()

        # selected_features = request.form.getlist('selected_features')
        # df = df[selected_features]

        # column = df.columns.tolist() if 'df' in locals() else []

       
        

        parameters = {
            "data": df.head(5).to_html(),
            "mean": m, 
            "skew": s, 
            "kurtosis": k, 
            "covariance": cov, 
            "correlation": corr,
            # "grouped_data": grouped_data,
            # "grouped_mean": grouped_mean,
            "grouped_skew": grouped_skew,
            "grouped_kurt": grouped_kurt,
            "grouped_cov": grouped_cov,
            "grouped_corr": grouped_corr,
            "grouped_stats": grouped_stats,
            # "column": column

            
        }
        

        return render_template("success.html", **parameters)  


def qualitative_features(df:pandas.DataFrame):
    qualitative_features = [feature for feature in df.columns if df[feature].dtype == "object"]

  #remove the coloumns if the number if unique values is more than 5
    for feature in qualitative_features:
        if df[feature].nunique() > 5:
            df.drop(feature, axis=1, inplace=True)

# Create a dictionary for each qualitative feature
    qualitative_feature_maps = {}
    qualitative_features = [feature for feature in df.columns if df[feature].dtype == "object"]

    for feature in qualitative_features:
        qualitative_feature_maps[feature] = {value: i for i, value in enumerate(df[feature].unique())}

# Iterate over the DataFrame and replace the qualitative values with their corresponding integer codes
    for feature in qualitative_features:
        df[feature] = df[feature].map(qualitative_feature_maps[feature])

    print (df)
    for col in df.columns:
         df[col].fillna(df[col].mean(), inplace=True)
    
    print (df)
    return df

     
  
if __name__ == '__main__':  
    app.run(debug=True)