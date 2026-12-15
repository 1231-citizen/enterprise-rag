"""会话存储、问题改写、多轮编排测试（全离线）。"""

from __future__ import annotations

import pytest

from rag.conversation import ChatService, QueryRewriter
from rag.exceptions import GenerationError, SessionNotFoundError
from rag.generation import Answerer, FakeLLM
from rag.schemas import Chunk, DocType, Hit, RetrievalResult, RetrievalTimings
from rag.storage.session_store import SqliteSessionStore


def make_hit(chunk_id: str, text: str) -> Hit:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id="doc_1",
        filename="员工手册.md",
        doc_type=DocType.MARKDOWN,
        chunk_index=1,
        text=text,
        char_start=0,
        char_end=len(text),
        page_no=1,
        page_end=1,
        token_count=5,
        strategy="recursive",
        size=512,
        overlap=64,
    )
    return Hit.from_chunk(chunk, score=0.9, rank=1, source="dense")


HITS = [make_hit("c1", "试用期最长不得超过六个月。")]


class RecordingRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits
        self.queries: list[str] = []

    def retrieve(self, query, *, top_k=None, threshold=None) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(
            hits=self._hits,
            timings=RetrievalTimings(total_ms=1),
            total_scanned=len(self._hits),
        )


@pytest.fixture()
def sessions(tmp_path) -> SqliteSessionStore:
    store = SqliteSessionStore(tmp_path / "rag.db")
    yield store
    store.close()


# --------------------------------------------------------------------------- #
# SessionStore
# --------------------------------------------------------------------------- #
def test_create_and_get_session(sessions):
    created = sessions.create_session("试用期咨询")

    loaded = sessions.get_session(created.session_id)

    assert loaded.session_id == created.session_id
    assert loaded.title == "试用期咨询"
    assert loaded.message_count == 0


def test_missing_session_raises(sessions):
    with pytest.raises(SessionNotFoundError):
        sessions.get_session("s_missing")


def test_append_and_history_are_ordered(sessions):
    session = sessions.create_session()

    sessions.append_message(session.session_id, "user", "第一个问题")
    sessions.append_message(session.session_id, "assistant", "第一个回答")
    sessions.append_message(session.session_id, "user", "第二个问题")

    history = sessions.history(session.session_id)

    assert [role for role, _ in history] == ["user", "assistant", "user"]
    assert history[0][1] == "第一个问题"
    assert sessions.get_session(session.session_id).message_count == 3


def test_history_limit_returns_latest(sessions):
    session = sessions.create_session()
    for index in range(5):
        sessions.append_message(session.session_id, "user", f"问题{index}")

    assert [content for _, content in sessions.history(session.session_id, limit=2)] == [
        "问题3",
        "问题4",
    ]


def test_clear_messages_keeps_session(sessions):
    session = sessions.create_session()
    sessions.append_message(session.session_id, "user", "问题")

    removed = sessions.clear_messages(session.session_id)

    assert removed == 1
    assert sessions.history(session.session_id) == []
    sessions.get_session(session.session_id)  # 会话本身仍在


def test_delete_session_cascades_messages(sessions):
    session = sessions.create_session()
    sessions.append_message(session.session_id, "user", "问题")

    sessions.delete_session(session.session_id)

    with pytest.raises(SessionNotFoundError):
        sessions.get_session(session.session_id)


def test_list_sessions_sorted_by_update(sessions):
    first = sessions.create_session("a")
    second = sessions.create_session("b")
    sessions.append_message(first.session_id, "user", "更新一下")

    listed = sessions.list_sessions()

    assert listed[0].session_id == first.session_id
    assert {item.session_id for item in listed} == {first.session_id, second.session_id}


def test_messages_roundtrip_citations(sessions):
    from rag.schemas import Citation

    session = sessions.create_session()
    citation = Citation(
        marker=1, chunk_id="c1", filename="员工手册.md", page_no=1, page_end=1, snippet="试用期"
    )
    sessions.append_message(
        session.session_id, "assistant", "答案 [1]", citations=[citation]
    )

    messages = sessions.messages(session.session_id)

    assert messages[0].citations[0].chunk_id == "c1"


# --------------------------------------------------------------------------- #
# QueryRewriter
# --------------------------------------------------------------------------- #
def test_rewriter_skips_llm_without_history():
    llm = FakeLLM(fixed_text="改写结果")

    result = QueryRewriter(llm).rewrite("那它的例外呢", [])

    assert result == "那它的例外呢"
    assert llm.calls == [], "没有历史就没有歧义，不该多花一次调用"


def test_rewriter_uses_llm_with_history():
    llm = FakeLLM(fixed_text="试用期可以延长吗")
    rewriter = QueryRewriter(llm)

    result = rewriter.rewrite("那它可以延长吗", [("user", "试用期多久"), ("assistant", "六个月")])

    assert result == "试用期可以延长吗"
    assert rewriter.last_rewritten is True
    assert len(llm.calls) == 1


def test_rewriter_falls_back_on_garbage():
    llm = FakeLLM(fixed_text="超长" * 500)

    result = QueryRewriter(llm, max_chars=20).rewrite("追问", [("user", "历史问题")])

    assert result == "追问"


def test_rewriter_falls_back_on_empty_output():
    llm = FakeLLM(fixed_text="   ")

    assert QueryRewriter(llm).rewrite("追问", [("user", "历史问题")]) == "追问"


def test_rewriter_falls_back_on_llm_error():
    llm = FakeLLM(fail_times=1)

    assert QueryRewriter(llm).rewrite("追问", [("user", "历史问题")]) == "追问"


# --------------------------------------------------------------------------- #
# ChatService
# --------------------------------------------------------------------------- #
def build_service(sessions, *, rewrite_text: str = "改写后的问题"):
    retriever = RecordingRetriever(HITS)
    answerer = Answerer(FakeLLM(fixed_text="试用期最长六个月。[1]"))
    rewriter = QueryRewriter(FakeLLM(fixed_text=rewrite_text))
    service = ChatService(retriever, answerer, sessions, rewriter=rewriter)
    return service, retriever


def test_first_turn_has_no_rewrite(sessions):
    service, retriever = build_service(sessions)
    session = sessions.create_session()

    outcome = service.ask(session.session_id, "试用期多久")

    assert retriever.queries == ["试用期多久"], "首轮没有历史，不该改写"
    assert outcome.rewritten is False
    assert outcome.answer.refused is False


def test_second_turn_rewrites_only_for_retrieval(sessions):
    service, retriever = build_service(sessions)
    session = sessions.create_session()
    service.ask(session.session_id, "试用期多久")

    outcome = service.ask(session.session_id, "那它可以延长吗")

    assert retriever.queries[-1] == "改写后的问题"
    assert outcome.answer.question == "那它可以延长吗", "生成阶段仍用原始问题"
    assert outcome.rewritten is True


def test_messages_are_persisted(sessions):
    service, _ = build_service(sessions)
    session = sessions.create_session()

    service.ask(session.session_id, "试用期多久")

    messages = sessions.messages(session.session_id)
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].citations[0].chunk_id == "c1"


def test_history_is_passed_to_answerer(sessions):
    service, _ = build_service(sessions)
    session = sessions.create_session()
    service.ask(session.session_id, "试用期多久")

    service.ask(session.session_id, "那它可以延长吗")

    # 第二轮生成时，prompt 里应当包含第一轮的历史
    answerer_llm = service._answerer._llm  # type: ignore[attr-defined]
    second_prompt = answerer_llm.calls[-1]
    roles = [message["role"] for message in second_prompt]
    assert roles.count("assistant") == 1


def test_unknown_session_raises(sessions):
    service, _ = build_service(sessions)

    with pytest.raises(SessionNotFoundError):
        service.ask("s_missing", "问题")


def test_empty_question_raises(sessions):
    service, _ = build_service(sessions)
    session = sessions.create_session()

    with pytest.raises(GenerationError):
        service.ask(session.session_id, "   ")
