from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from production_ai_engineering_tool_integration import audit
from production_ai_engineering_tool_integration.database import Base
from production_ai_engineering_tool_integration.models import AuditEvent


def test_record_audit_event_commits_to_database(monkeypatch) -> None:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    test_session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(audit, "SessionLocal", test_session_factory)

    try:
        audit.record_audit_event(
            event_type="tool.call",
            outcome="started",
            request_id="request-test-1",
            resource="research",
            action="search",
            resource_id="query-test-1",
        )

        with test_session_factory() as session:
            event = session.scalar(select(AuditEvent))

            assert event is not None
            assert event.event_type == "tool.call"
            assert event.outcome == "started"
            assert event.request_id == "request-test-1"
            assert event.resource == "research"
            assert event.action == "search"
            assert event.resource_id == "query-test-1"
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()
