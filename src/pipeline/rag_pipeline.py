import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.indexing.index import Search


class RagPipeline:
    def __init__(self):
        self.search_obj = Search()
        self.model_name = "Qwen/Qwen3-0.6B"
        """Loads the tokenizer we download earlier"""
        self.tokenizer = AutoTokenizer.from_pretrained(
        self.model_name
    )
        """Loads Qwen's learned weights into RAM ,
        We specify torch.float32, meaning each parameter is represented
        using 32-bit floating-point numbers."""
        self.model = AutoModelForCausalLM.from_pretrained(
        self.model_name,
        dtype=torch.float32
    )
        """I'm going to use this model to make predictions and
          what evagenerate answers, not to train it"""
        self.model.eval()

    """takes the query and find the top k relevant chunks and returns them"""
    def retrieve(self, query: str, k: int = 5):
        retrieved_chunks = self.search_obj.top_k(query, k)
        return retrieved_chunks


    """build the context by adding all the relevant chunks into one string,
    and pass it as a parameter to the LLM prompt."""
    def build_context(self, retreived_chunks) -> str:
        context = "\n\n".join(
            chunk.content for chunk in retreived_chunks
        )
        return context

    def generate_answer(self, query: str, context: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a vLLM codebase assistant. "
                    "Use only the provided context to answer. "
                    "Be accurate and concise. Never guess. "
                    "If evidence is insufficient, say so. "
                    "Do not generate reasoning or analysis. "
                    "Return only the final answer, with no <think> tags "
                    "or intermediate text."
                    "give me only the answer without thinking process"
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query}"
            }
        ]
        """apply_chat.. converts our message into the format excpected by Qwen3"""
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
            )
        """pt means PyTorch tensors"""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )
        """gradients ,tells the model how to adjust its parameter
        to reduce its errors during training"""
        """we don't need to calculate how Qwen should change its weights
        because we're not trying to teach anything, for Less memory consumption"""
        """ do_sample=False means using greedy decoding ,choosing the token with
                the highest probability """
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=300,
                
                do_sample=False
            )
        answer = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return answer.strip()

    def answer_question(self, query: str, k: int = 5) -> str:
        retrieved_chunks = self.retrieve(query, k)
        context = self.build_context(retrieved_chunks)
        answer = self.generate_answer(query, context)
        return answer
        

    def answer_dataset(self, dataset_path: str, save_directoy: str):
        pass


def pipeline():
    pass

rag = RagPipeline()

chunks = rag.retrieve(
    "What determines whether vLLM's sampler returns Pythonized results or deferred Pythonization arguments?",
    k=5
)
answer = rag.answer_question("What determines whether vLLM's sampler returns Pythonized results or deferred Pythonization arguments?")
print(f"{answer}")