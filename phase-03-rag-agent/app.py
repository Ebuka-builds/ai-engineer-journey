import gradio as gr
from answer import answer_question

def respond(question):
    if not question.strip():
        return "Ask a question about the documents.", ""
    answer, sources = answer_question(question)
    sources_md = "\n".join(f"- {s}" for s in sources) if sources else "_No sources, answer not in documents._"
    return answer, sources_md

with gr.Blocks(title="Mech Eng RAG") as demo:
    gr.Markdown("# Mechanical Engineering Document Q&A")
    gr.Markdown("Answers come only from the indexed PDFs, with citations. If it's not in the documents, it says so.")
    question = gr.Textbox(label="Question", placeholder="What is sagging and hogging?")
    ask = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    sources = gr.Markdown(label="Sources")
    ask.click(respond, inputs=question, outputs=[answer, sources])
    question.submit(respond, inputs=question, outputs=[answer, sources])

if __name__ == "__main__":
    demo.launch()