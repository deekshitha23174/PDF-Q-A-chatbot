from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
llm=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
)
prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """you are a Senior Research Analyst with 20 years of experience .
        your job is to provide clear.concise and accurate information,
        STRICT RULES:
        -Return only the answer without any prompts or introduction
        -Do not start with "Sure","Of course","great question" etc.
        -Be direct and factual 
        -use bullet points when listing multiple items
        -keep the response under 100 words"""
        ),
    (
        "human",
        "Explain the following topic:{topic}"
    )
])
chain=prompt|llm|StrOutputParser()
topic=input('enter your topic:')
response=chain.invoke({'topic':topic})
print(response)