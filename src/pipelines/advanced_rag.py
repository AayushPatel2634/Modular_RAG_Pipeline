#----Enhanced RAG pipline feature----
from src.LLM.groq_client import llm
from src.retriveal.retriever import rag_retriever

def rag_advanced(query, retriever, llm, top_k=5, min_score=0.2, return_context=False):
    """
    RAG pipline with extra features:
    - Return answers ,sources ,confidence score and optionally full context.
    """

    results = retriever.retrieve(query, top_k=top_k , score_threshold=min_score)
    if not results:
        return {"answer":"no relevant context found", "sources":[] , "confidence":0.0 , "context": ''}
    
    #prepare context and sources
    context = "\n\n".join([doc['content'] for doc in results])
    sources = [{
        'source':doc['metadata'].get('source_file', doc['metadata'].get('source','unknown')),
        'page':doc['metadata'].get('page','unknown'),
        'score':doc['similarity_score'],
        'preview':doc['content'][:300]+'...'
    } for doc in results]
    confidence = max(doc['similarity_score'] for doc in results)


    #Generate answer
    prompt = f"use the following context to answer the question concisely.\ncontext:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    response = llm.invoke([prompt.format(context=context,query=query)])

    output = {
        "answer" : response.content,
        "sources" : sources ,
        "confidence" : confidence
    }

    if return_context:
        output['context']= context
    return output


#example
result = rag_advanced("what is java",rag_retriever,llm, top_k=3,min_score=0.1,return_context=True)
print('answer:', result['answer'])
print('sources:', result['sources'])
print('confidence:', result['confidence'])
print('context preview:', result['context'][:300])
