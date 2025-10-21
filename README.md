# AI-Powered Travel & Marketing Assistant

An intelligent assistant that helps users **discover, rank, and market tourist places** using AI-powered search, sentiment analysis, and generative content creation.

## Features:

- Natural-language place search (Qwen + ChromaDB)
- Kazakh–Russian sentiment analysis (DistilBERT)
- Gemini API for SEO posts, emails, and captions
- Custom ranking combining sentiment + popularity
- A/B testing simulation for marketing optimization

## Setup:
pip install -r requirements.txt
uvicorn main:app --reload

Additionally, install and unzip the trained model from the link below: 
https://drive.google.com/file/d/1sedAbZkdy9MaqSaB2qEsizMyPKivUrUH/view?usp=sharing

Create a .env file in the project root and specify your Google API key:
GENAI_API_KEY=your_google_api_key_here

