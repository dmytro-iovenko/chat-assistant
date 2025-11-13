import gradio as gr

def reply(message, history):
    # simple echo-bot starter
    return f"you said: {message}"

demo = gr.ChatInterface(fn=reply, title="My Chat Assistant")
if __name__ == "__main__":
    demo.launch()
