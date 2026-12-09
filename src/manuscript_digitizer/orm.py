"""
SQLAlchemy models for the extraction database.

  documents  – one row per processed image file
  persons    – one row per extracted individual
  rituals    – one row per ritual date/event linked to a person
  locations  – normalized unique place names

The schema is plain SQL types only, so the same models run on SQLite (the
default) and on PostgreSQL through ``MANUSCRIPT_DATABASE_URL``.
"""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_name: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    bahi_number: Mapped[Optional[str]] = mapped_column(String(64))
    folio_number: Mapped[Optional[str]] = mapped_column(String(64))
    processed_at: Mapped[float] = mapped_column(Float, nullable=False)
    record_count: Mapped[int] = mapped_column(Integer, default=0)

    persons: Mapped[List[Person]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Location(Base):
    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(256), unique=True, nullable=False)


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    individual_id: Mapped[Optional[str]] = mapped_column(String(64))
    given_name: Mapped[Optional[str]] = mapped_column(String(256))
    surname: Mapped[Optional[str]] = mapped_column(String(256))
    gender: Mapped[Optional[str]] = mapped_column(String(32))
    relation: Mapped[Optional[str]] = mapped_column(String(256))
    caste: Mapped[Optional[str]] = mapped_column(String(128))
    subcaste: Mapped[Optional[str]] = mapped_column(String(128))
    place: Mapped[Optional[str]] = mapped_column(String(256))
    family_id: Mapped[Optional[str]] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    flagged: Mapped[int] = mapped_column(Integer, default=0)
    additional_info: Mapped[Optional[str]] = mapped_column(Text)

    document: Mapped[Document] = relationship(back_populates="persons")
    rituals: Mapped[List[Ritual]] = relationship(
        back_populates="person", cascade="all, delete-orphan", passive_deletes=True
    )


class Ritual(Base):
    __tablename__ = "rituals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    person_id: Mapped[int] = mapped_column(
        ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    ritual_date_text: Mapped[Optional[str]] = mapped_column(String(256))
    ritual_date_gregorian: Mapped[Optional[str]] = mapped_column(String(32))
    whose_ritual: Mapped[Optional[str]] = mapped_column(String(256))
    family_id: Mapped[Optional[str]] = mapped_column(String(64))

    person: Mapped[Person] = relationship(back_populates="rituals")


# Secondary indexes, created with the tables. They are listed here so the
# query benchmark can drop them for its baseline and build them again.
INDEXES = [
    # Covers the name lookups and the distinct-name scan of fuzzy search.
    Index("idx_persons_full_name", Person.given_name, Person.surname),
    Index("idx_persons_caste", Person.caste),
    Index("idx_persons_place", Person.place),
    Index("idx_persons_family", Person.family_id),
    Index("idx_persons_flagged", Person.flagged),
    Index("idx_rituals_date", Ritual.ritual_date_gregorian),
    Index("idx_rituals_family", Ritual.family_id),
    Index("idx_locations_name", Location.normalized_name),
    # Foreign keys: every person query joins its ritual, opening a document lists its
    # persons, and re-processing a page deletes its rows by document. SQLite does not
    # index foreign keys by itself, so without these each of those is a full scan.
    Index("idx_persons_document", Person.document_id),
    Index("idx_rituals_person", Ritual.person_id),
    Index("idx_rituals_document", Ritual.document_id),
]
