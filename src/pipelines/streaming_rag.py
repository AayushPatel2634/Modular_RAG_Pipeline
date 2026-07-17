#Advance RAG pipeline: Streaming ,Citation ,History ,Summeriazation...
from typing import List, Dict, Any
import time
from src.LLM.groq_client import llm
from src.retriveal.retriever import rag_retriever

class ADVANCERAGPipeline:

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.history = [] #store query history

    def query(self, question: str, top_k: int=5, min_score: float=0.2, stream: bool= False, summerize: bool=False):
        #Retrieve relevant document
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)
        if not results:
            answer = "no relevant context found"
            sources = []
            context = ""
        else:
            context = "\n\n".join([doc['content'] for doc in results])
            sources = [{
                'source': doc['metadata'].get('source_file',doc['metadata'].get('source','unknown')),
                'page': doc['metadata'].get('page','unknown'),
                'score': doc['similarity_score'],
                'preview': doc['content'][:120]+ '...'
                
            }for doc in results]

            #streaming answer stimulation
            prompt = f"""use the following context to answer the question concisely.\ncontext:\n{context}\n\nQuestion: {question}"""
            if stream:
                print("streaming answer:")
                for i in range(0, len(prompt), 80):
                    print(prompt[i:i+80], end='', flush= True)
                    time.sleep(0.05)
                print()
            response=self.llm.invoke([prompt.format(context=context, question= question)])
            answer= response.content

        #add citation to answer
        citations =[f"[{i+1}] {src['source']}(page{src['page']})" for i ,src in enumerate(sources)]
        answer_with_citation= answer + "\n\ncitation:\n" + "\n".join(citations) if citations else answer

        #optionally summerize answer
        if summerize and answer:
            summery_prompt = f"summerize the following answer in 2 sentences:\n{answer}"
            summery_resp = self.llm.invoke([summery_prompt])
            summary = summery_resp.content

        #store query history
        self.history.append({
            'question':question,
            'answer': answer,
            'sources': sources,
            'summary':summary,
        })

        return {
            'question': question,
            'answer': answer_with_citation,
            'sources':sources,
            'summary':summary, 
            'history':self.history

        }
#Example usage
adv_rag = ADVANCERAGPipeline(rag_retriever, llm)
result = adv_rag.query('what is java', top_k=3, min_score=0.1, stream=True, summerize=True)
print("\n Final answer:", result['answer'])
print("summary:", result['summary'])
print("History:", result['history'][-1])

