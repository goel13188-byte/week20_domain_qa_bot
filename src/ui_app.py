
import gradio as gr
from rag_chain import answer_query

def chat(q):
    ans, score = answer_query(q)
    return f"Answer:\n{ans}\n\nConfidence: {score:.2f}"

gr.Interface(
    fn=chat,
    inputs="text",
    outputs="text",
    title="Week 20 Domain Q&A Bot"
).launch()
