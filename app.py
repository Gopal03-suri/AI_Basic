import pandas as pd
from flask import Flask, render_template, request
from job_recommender import tfidf_search

app = Flask(__name__)

# ── Load & merge product datasets once at startup ─────────────────────────────
_india = pd.read_csv(r"job_title_des.csv\india_products_dataset_100.csv")
_india = _india.rename(columns={"ProductName": "Title", "Category": "Sub Category", "PriceINR": "Price"})
_india["Price"] = _india["Price"].astype(str) + " INR"
_india["combined"] = (_india["Title"].fillna("") + " " +
                      _india["Sub Category"].fillna("") + " " +
                      _india["Brand"].fillna("") + " " +
                      _india["Description"].fillna(""))

_elec = pd.read_csv(r"job_title_des.csv\ElectronicsData.csv")
_elec["combined"] = (_elec["Title"].fillna("") + " " +
                     _elec["Sub Category"].fillna("") + " " +
                     _elec["Feature"].fillna(""))

_products = pd.concat(
    [_india[["Title", "Sub Category", "Price", "combined"]],
     _elec[["Title",  "Sub Category", "Price", "combined"]]],
    ignore_index=True
)


@app.route("/")
def landing():
    return render_template("index.html")


@app.route("/jobs")
def job_finder():
    return render_template("job_finder.html", active="jobs")


@app.route("/products", methods=["GET", "POST"])
def products():
    results = []
    query = ""
    empty_query = False

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if not query:
            empty_query = True
        else:
            top = tfidf_search(_products, "combined", query, top_n=8)
            top = top[top["Score (%)"] >= 5.0]
            results = top[["Title", "Sub Category", "Price", "Score (%)"]].to_dict(orient="records")

    return render_template("products.html",
                           active="products",
                           results=results,
                           query=query,
                           empty_query=empty_query)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
