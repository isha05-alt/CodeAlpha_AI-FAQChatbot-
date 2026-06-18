import tkinter as tk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# FAQ Dataset
faq_questions = [
    "What is Python?",
    "What is Java?",
    "What is Artificial Intelligence?",
    "Who created Python?",
    "What is Machine Learning?",
    "What is Data Science?"
]

faq_answers = [
    "Python is a popular programming language.",
    "Java is an object-oriented programming language.",
    "Artificial Intelligence is the simulation of human intelligence by machines.",
    "Python was created by Guido van Rossum.",
    "Machine Learning is a branch of AI that learns from data.",
    "Data Science involves extracting insights from data."
]

# TF-IDF
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq_questions)

def ask_question():

    user_input = entry.get()

    if not user_input:
        return

    user_vector = vectorizer.transform([user_input])

    similarity_scores = cosine_similarity(user_vector, faq_vectors)

    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]

    if best_score > 0.7:
        response = faq_answers[best_match_index]
    else:
        response = "Sorry, I couldn't find a relevant answer."

    chat_box.insert(tk.END, "You: " + user_input + "\n")
    chat_box.insert(tk.END, "Bot: " + response + "\n\n")

    entry.delete(0, tk.END)

# GUI
root = tk.Tk()
root.title("FAQ Chatbot")
root.geometry("600x800")
root.configure(bg="#3e76ae")

title = tk.Label(
    root,
    text="AI FAQ Chatbot",
    font=("Arial", 22, "bold"),
    bg="#3e76ae",
    fg="white"
)
title.pack(pady=10)

subtitle = tk.Label(
    root,
    text="Ask any question from the examples below",
    font=("Arial", 11),
    bg="#3e76ae",
    fg="white"
)
subtitle.pack()


examples = tk.Label(
    root,
    text="""
Examples:
• What is Python?
• What is Java?
• Who created Python?
• What is Artificial Intelligence?
• What is Machine Learning?
• What is Data Science?
""",
    font=("Arial", 10),
    justify="left",
    bg="#3e76ae",
    fg="white"
)
examples.pack(pady=10)


chat_box = tk.Text(
    root,
    width=45,
    height=18,
    font=("Arial", 14)
)
chat_box.pack(pady=10)

entry = tk.Entry(
    root,
    width=50,
    font=("Arial", 12)
)
entry.pack(pady=10)

ask_button = tk.Button(
    root,
    text="Ask",
    command=ask_question,
    font=("Arial", 12)
)
ask_button.pack(pady=10)

root.mainloop()