
from rag_chain import answer_query

questions = [
    "What is this document about?",
    "Summarize the topic."
]

for q in questions:
    ans, conf = answer_query(q)
    print("Q:", q)
    print("A:", ans)
    print("Confidence:", conf)
    print("-"*40)
