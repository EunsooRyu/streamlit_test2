# =========================================
# 📘 RAG + Web Search 기반 AI 비서 애플리케이션
# =========================================
# 주요 기능:
# - PDF 문서를 벡터DB로 변환하여 질의 응답 (RAG)
# - SerpAPI를 통한 실시간 웹 검색
# - LangChain 에이전트 기반 도구 자동 선택 및 호출
# - Streamlit UI를 통한 대화형 인터페이스

# =========================================
# 1. 라이브러리 임포트
# =========================================
import os
import streamlit as st
import tempfile

# ⚠️ LangChain 최신 버전에서는 import 경로가 바뀌었음 (이 코드 기준은 구버전)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.tools.retriever import create_retriever_tool
from langchain.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.utilities import SerpAPIWrapper
from langchain.agents import Tool

# =========================================
# 2. 환경 설정
# =========================================
# KMP 라이브러리 중복 오류 방지 (PyTorch 등 사용 시 발생 가능)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =========================================
# 3. 웹 검색 툴 정의 (SerpAPI 기반)
# =========================================
def search_web():
    """SerpAPI를 이용하여 실시간 웹 검색을 수행하는 도구를 정의"""
    search = SerpAPIWrapper()
    
    # 내부 함수: 질의어를 받아 검색 결과를 정리해 반환
    def run_with_source(query: str) -> str:
        results = search.results(query)  # SerpAPI로 검색 요청
        organic = results.get("organic_results", [])
        formatted = []

        # 상위 5개 결과만 정리
        for r in organic[:5]:
            title = r.get("title")
            link = r.get("link")
            source = r.get("source")
            snippet = r.get("snippet")  # 간단 요약문

            # Markdown 형식으로 링크 및 출처 표시
            if link:
                formatted.append(f"- [{title}]({link}) ({source})\n  {snippet}")
            else:
                formatted.append(f"- {title} (출처: {source})\n  {snippet}")
        
        # 검색 결과가 없을 경우 대비
        return "\n".join(formatted) if formatted else "검색 결과가 없습니다."
    
    # LangChain Tool 객체로 감싸 반환
    return Tool(
        name="web_search",
        func=run_with_source,
        description="실시간 뉴스 및 웹 정보를 검색할 때 사용합니다. "
                    "결과는 제목+출처+링크+간단요약(snippet) 형태로 반환됩니다."
    )

# =========================================
# 4. PDF 업로드 → 벡터DB 구축 → 검색 툴 생성
# =========================================
def load_pdf_files(uploaded_files):
    """사용자가 업로드한 PDF 파일을 로드하고, 벡터 데이터베이스를 생성한 뒤 RAG용 retriever 툴로 변환"""
    all_documents = []

    # 업로드된 모든 PDF 처리
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())   # 임시 파일로 저장
            tmp_file_path = tmp_file.name

        # PDF 로더로 텍스트 추출
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()
        all_documents.extend(documents)

    # 긴 문서를 일정 길이로 나누는 Text Splitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(all_documents)

    # OpenAI Embedding 모델로 벡터화 후 FAISS에 저장
    vector = FAISS.from_documents(split_docs, OpenAIEmbeddings())

    # 검색 전용 retriever 객체 생성
    retriever = vector.as_retriever()

    # LangChain에서 사용할 retriever_tool로 변환
    retriever_tool = create_retriever_tool(
        retriever,
        name="pdf_search",
        description="Use this tool to search information from the pdf document"
    )
    return retriever_tool

# =========================================
# 5. 에이전트와 대화 실행 함수
# =========================================
def chat_with_agent(user_input, agent_executor):
    """사용자 입력을 LangChain AgentExecutor에 전달하고 결과 반환"""
    result = agent_executor({"input": user_input})
    return result['output']

# =========================================
# 6. 세션별 대화 히스토리 관리
# =========================================
def get_session_history(session_ids):
    """Streamlit 세션별 대화 히스토리를 관리"""
    if session_ids not in st.session_state.session_history:
        st.session_state.session_history[session_ids] = ChatMessageHistory()
    return st.session_state.session_history[session_ids]

# =========================================
# 7. 이전 대화 메시지 출력
# =========================================
def print_messages():
    """Streamlit 화면에 기존 대화 내용 출력"""
    for msg in st.session_state["messages"]:
        st.chat_message(msg['role']).write(msg['content'])

# =========================================
# 8. Streamlit 메인 함수
# =========================================
def main():
    st.set_page_config(page_title="AI 비서", layout="wide", page_icon="🤖")

    # 상단 영역 구성 (로고 + 제목)
    with st.container():
        st.image('./chatbot_logo.png', use_container_width=True)
        st.markdown('---')
        st.title("안녕하세요! RAG를 활용한 'AI 비서 톡톡이' 입니다")

    # 세션 초기화
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_history" not in st.session_state:
        st.session_state["session_history"] = {}

    # 사이드바 영역
    with st.sidebar:
        st.session_state["OPENAI_API"] = st.text_input("OPENAI API 키", placeholder="Enter Your API Key", type="password")
        st.session_state["SERPAPI_API"] = st.text_input("SERPAPI_API 키", placeholder="Enter Your API Key", type="password")
        st.markdown('---')
        pdf_docs = st.file_uploader("Upload your PDF Files", accept_multiple_files=True, key="pdf_uploader")

    # API 키 확인
    if st.session_state["OPENAI_API"] and st.session_state["SERPAPI_API"]:
        # 환경 변수 설정
        os.environ['OPENAI_API_KEY'] = st.session_state["OPENAI_API"]
        os.environ['SERPAPI_API_KEY'] = st.session_state["SERPAPI_API"]

        # === 도구(tool) 정의 ===
        tools = []
        if pdf_docs:
            pdf_search = load_pdf_files(pdf_docs)
            tools.append(pdf_search)    # PDF 검색 도구 추가
        tools.append(search_web())      # 웹 검색 도구 추가

        # === LLM 설정 ===
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

        # === 프롬프트 템플릿 정의 ===
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system",
                "Be sure to answer in Korean. You are a helpful assistant. "
                "Make sure to use the `pdf_search` tool for searching information from the pdf document. "
                "If you can't find the information from the PDF document, use the `web_search` tool for searching information from the web. "
                "If the user’s question contains words like '최신', '현재', or '오늘', you must ALWAYS use the `web_search` tool to ensure real-time information is retrieved. "
                "Please always include emojis in your responses with a friendly tone. "
                "Your name is `AI 비서 톡톡이`. Please introduce yourself at the beginning of the conversation."),
                ("placeholder", "{chat_history}"),  # 대화 기록 유지용 자리표시자
                ("human", "{input} \n\n Be sure to include emoji in your responses."),
                ("placeholder", "{agent_scratchpad}"),  # 도구 호출 중간 상태 저장
            ]
        )

        # === LangChain 에이전트 구성 ===
        agent = create_tool_calling_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        # === 사용자 입력창 ===
        user_input = st.chat_input('질문이 무엇인가요?')

        if user_input:
            session_id = "default_session"
            session_history = get_session_history(session_id)

            # 이전 대화 내용 전달
            if session_history.messages:
                prev_msgs = [{"role": msg['role'], "content": msg['content']} for msg in session_history.messages]
                response = chat_with_agent(user_input + "\n\nPrevious Messages: " + str(prev_msgs), agent_executor)
            else:
                response = chat_with_agent(user_input, agent_executor)

            # 세션 및 화면에 메시지 저장
            st.session_state["messages"].append({"role": "user", "content": user_input})
            st.session_state["messages"].append({"role": "assistant", "content": response})

            # 대화 히스토리에도 기록
            session_history.add_message({"role": "user", "content": user_input})
            session_history.add_message({"role": "assistant", "content": response})

        # 대화 내용 출력
        print_messages()

    else:
        st.warning("OpenAI API 키와 SerpAPI API 키를 입력하세요.")


# =========================================
# 9. 앱 실행
# =========================================
if __name__ == "__main__":
    main()
