
def rag_simple(query, retriever, llm, top_k=3):
    ##retrieve the context
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc['content'] for doc in results]) if results else ""
    if not context:
        return "no relevant context found to answer the question"
    
    ##generate the answer using groq llm

    prompt=f"""use the following context to answer the question concisely.
        context:
        {context}
        
        question:{query}   

        Answer:"""
    
    response = llm.invoke([prompt.format(context=context,query=query)])
    return response.content

###To Check
###answer = rag_simple("what is java",rag_retriever, llm)
###print(answer)