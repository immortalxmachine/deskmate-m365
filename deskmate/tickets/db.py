"""SQLite persistence for tickets with SQLAlchemy 2.0 ORM."""

import json
from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from deskmate.tickets.models import SupportTicket, TicketOut


class Base(DeclarativeBase):
    pass


class TicketRow(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    session_id: Mapped[str] = mapped_column(String(64), default="default")
    product: Mapped[str] = mapped_column(String(20))
    category: Mapped[str] = mapped_column(String(20))
    severity: Mapped[str] = mapped_column(String(10))
    summary: Mapped[str] = mapped_column(Text)
    steps_tried: Mapped[str] = mapped_column(Text, default="[]")  # JSON list stored as text
    source: Mapped[str] = mapped_column(String(10), default="llm")


class TicketRepository:
    def __init__(self, db_url: str):
        # check_same_thread=False lets FastAPI's worker threads share the SQLite connection.
        args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self.engine = create_engine(db_url, connect_args=args)
        Base.metadata.create_all(self.engine)  # create the table on first run
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def save(self, ticket: SupportTicket, session_id: str = "default", source: str = "llm") -> TicketOut:
        row = TicketRow(
            session_id=session_id,
            product=ticket.product,
            category=ticket.category,
            severity=ticket.severity,
            summary=ticket.summary,
            steps_tried=json.dumps(ticket.steps_tried),
            source=source,
        )
        with self.sessions() as session:
            session.add(row)
            session.commit()
        return self._to_out(row)

    def list(self, limit: int = 50) -> list[TicketOut]:
        with self.sessions() as session:  # type: Session
            rows = session.scalars(select(TicketRow).order_by(TicketRow.id.desc()).limit(limit)).all()
        return [self._to_out(r) for r in rows]

    @staticmethod
    def _to_out(row: TicketRow) -> TicketOut:
        return TicketOut(
            id=row.id,
            created_at=row.created_at.isoformat(timespec="seconds"),
            session_id=row.session_id,
            product=row.product,
            category=row.category,
            severity=row.severity,
            summary=row.summary,
            steps_tried=json.loads(row.steps_tried),
            source=row.source,
        )
