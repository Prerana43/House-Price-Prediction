from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

price_model = pickle.load(open('price_model.pkl', 'rb'))
category_model = pickle.load(open('category_model.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        area = float(request.form['GrLivArea'])
        bedrooms = float(request.form['BedroomAbvGr'])
        bathrooms = float(request.form['FullBath'])
        quality = float(request.form['OverallQual'])
        year = float(request.form['YearBuilt'])
    except:
        return render_template('index.html', data="Invalid input", category="Invalid input")

    arr = np.array([area, bedrooms, bathrooms, quality, year]).reshape(1, -1)

    price = int(price_model.predict(arr)[0])
    category_val = category_model.predict(arr)[0]

    if category_val == 0:
        category = "Low Price House"
    elif category_val == 1:
        category = "Medium Price House"
    else:
        category = "High Price House"

    return render_template('index.html', data=price, category=category)


if __name__ == '__main__':
    app.run(debug=True)