# CS614-final-project

The "cold start problem" refers to recommendation systems, where techniques such as collaborative filtering fail due to a lack of historical user-system interactions. 

For our final project, we trained two classifiers based on global and session-specific data to predict which user-personalized set of responses are better. We also had a rule of always predicted the longer response as our baseline to beat.

We used the Kaggle dataset ["Chatbot Arena Human Preferences dataset (140k)”](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) from Hugging Face, discarding around 50% of the dataset due to it being in a non-English language.

To run the demonstration of our classifiers, clone the repo, then run

Clone the Repository
```
git clone https://github.com/persinammon4/CS6140-finalproject
cd CS6140-finalproject
```
To install the required packages from the requirement.txt file use
```
pip install -r requirements.txt
```
Run the Demo
```
streamlit run app.py
```
and navigate to `http://localhost:8501` to view the interactive app.

We are collecting a test dataset for the models; if interested in contributing, feel free to submit a PR with a csv of message history, predicted best LLM, and user-chosen best LLM. There is a Download CSV button on the app to facilitate this.
