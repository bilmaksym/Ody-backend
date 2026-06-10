import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def new_id() -> str:
    return str(uuid.uuid4())


class Trip(Base):
    __tablename__ = "trips"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    user_id: Mapped[Optional[str]] = mapped_column(String, nullable=True, index=True)
    status: Mapped[str] = mapped_column(String, default="planning")  # planning | confirmed | active | completed

    # Raw context extracted from voice/text
    origin_city: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    origin_country: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    destination_country: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    destination_city: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    date_start: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    date_end: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    flexibility_days: Mapped[int] = mapped_column(Integer, default=0)
    duration_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    travelers: Mapped[int] = mapped_column(Integer, default=0)
    budget_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    budget_currency: Mapped[str] = mapped_column(String, default="EUR")

    travel_style: Mapped[Optional[str]] = mapped_column(String, nullable=True)  # family | business | friends | solo
    must_haves: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array as text
    avoid: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array as text

    # Discovery fields populated by the LLM during the clarifying conversation.
    # See KNOWLEDGE_PROFILE in app/services/ai_orchestrator.py for what each one captures.
    # All are nullable because each trip type cares about a different subset.
    kids_ages: Mapped[Optional[str]] = mapped_column(Text, nullable=True)        # family
    meeting_purpose: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # business
    trip_driver: Mapped[Optional[str]] = mapped_column(Text, nullable=True)      # solo
    group_vibe: Mapped[Optional[str]] = mapped_column(Text, nullable=True)       # friends
    vibe: Mapped[Optional[str]] = mapped_column(Text, nullable=True)             # family — beach/city/nature/mix
    comfort_level: Mapped[Optional[str]] = mapped_column(Text, nullable=True)    # solo — backpacker/mid/comfort/premium
    country_count: Mapped[Optional[str]] = mapped_column(Text, nullable=True)    # one country / multi / continent open

    # Which strategy the user picked
    selected_strategy_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # Budget breakdown (JSON text)
    budget_breakdown: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=func.now(), onupdate=func.now())

    points: Mapped[list["TripPoint"]] = relationship(
        back_populates="trip", cascade="all, delete-orphan", order_by="TripPoint.position"
    )
    segments: Mapped[list["TripSegment"]] = relationship(
        back_populates="trip", cascade="all, delete-orphan"
    )
    strategies: Mapped[list["TripStrategy"]] = relationship(
        back_populates="trip", cascade="all, delete-orphan"
    )


class TripPoint(Base):
    __tablename__ = "trip_points"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    trip_id: Mapped[str] = mapped_column(ForeignKey("trips.id"), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)

    city: Mapped[str] = mapped_column(String)
    country: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    point_type: Mapped[str] = mapped_column(String, default="stay")  # origin | transit | transit_airport | stay | destination
    nights: Mapped[int] = mapped_column(Integer, default=0)

    lat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lng: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    trip: Mapped["Trip"] = relationship(back_populates="points")


class TripSegment(Base):
    __tablename__ = "trip_segments"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    trip_id: Mapped[str] = mapped_column(ForeignKey("trips.id"), index=True)

    from_point_id: Mapped[str] = mapped_column(String)
    to_point_id: Mapped[str] = mapped_column(String)

    mode: Mapped[str] = mapped_column(String)  # flight | train | bus | car | ferry
    estimated_duration_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    estimated_price_eur: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    trip: Mapped["Trip"] = relationship(back_populates="segments")


class TripStrategy(Base):
    __tablename__ = "trip_strategies"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    trip_id: Mapped[str] = mapped_column(ForeignKey("trips.id"), index=True)

    strategy_key: Mapped[str] = mapped_column(String)  # express | economy | comfort
    label: Mapped[str] = mapped_column(String)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    total_price_eur: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    travel_time_hours: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    transfers: Mapped[int] = mapped_column(Integer, default=0)
    comfort_score: Mapped[int] = mapped_column(Integer, default=3)  # 1-5

    # Full strategy as JSON snapshot (points + segments + budget)
    snapshot: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    trip: Mapped["Trip"] = relationship(back_populates="strategies")
