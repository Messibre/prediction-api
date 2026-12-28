"""The migrations on an old, messy database: open rules, duplicates, empty values and mixed department names."""

from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest

from .conftest import seed

PORT = int(seed.URL.rsplit(":", 1)[1]) + 1
ROOT = Path(__file__).resolve().parents[1]
MESS = """
alter table notifications alter column user_email set not null;
alter table notification_preferences alter column user_email set not null;
alter table pricing_approvals drop constraint pricing_approvals_date_room_type_key;
alter table staffing_ratios alter column is_active drop not null;
insert into staff(name,department) values ('A','F & B'),('B','Front of House'),('C','ጽዳት'),('D','ጥበቃ'),('E','1st Aid'),('F','House Keeping');
insert into staffing_rules(department,guest_ratio,min_staff,hourly_rate) values ('Housekeeping',10,1,50),('house keeping',12,1,50),('front_desk',20,1,50);
insert into staffing_ratios(department,guest_ratio,min_staff,is_active) values ('Housekeeping',15,3,null);
insert into forecast_overrides(date,new_prediction,created_at) values ('2026-01-01',10,null),('2026-01-01',20,null),('2026-01-02',5,now()),('2026-01-02',6,null);
insert into staff_overrides(date,department,approved_count,updated_at) values ('2026-01-01','F&B',1,null),('2026-01-01','F & B',2,null);
insert into pricing_approvals(date,room_type,approved_price,created_at) values ('2026-01-01','S',1,null),('2026-01-01','S',2,now()),('2026-01-01','S',3,null);
insert into daily_occupancy(date,rooms_sold) values ('2026-01-01',-4);
alter table staff enable row level security;
create policy "Enable read for all" on staff for select using (true);
create policy "Users can edit" on feedback for all to authenticated using (true) with check (true);
create table payroll(id int); create view staff_summary as select * from staff;
create function open_door() returns bigint language sql security definer as 'select count(*) from staff';
grant all on all tables in schema public to anon, authenticated;
"""


@contextmanager
def new_db(name):
    base = f"postgres://postgres:postgres@localhost:{PORT}"
    with psycopg.connect(f"{base}/postgres", autocommit=True) as admin:
        admin.execute(f"drop database if exists {name} with (force)")
        admin.execute(f"create database {name} template template0")
        with psycopg.connect(f"{base}/{name}", autocommit=True) as db:
            yield db
        admin.execute(f"drop database {name} with (force)")


@pytest.fixture
def old_db():
    with new_db("messy") as db:
        run(db, "migrations/0001_baseline.up")
        db.execute(MESS)
        yield db


# The live database as the read-only check of 28 Dec 2026 described it: no events.id, no events.description, no feedback table
# but a guest_feedback, no unique rules on the two rule tables, and other names for the departments. Rows are invented.
LIVE = """
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
drop table feedback;
create table guest_feedback(id bigserial primary key, date date, guest_name text, rating int, comment text, sentiment text, source text, created_at timestamptz default now());
insert into guest_feedback(date,guest_name,rating,comment,sentiment,source) values
  ('2026-01-01','A',5,'Good','Positive','survey'),('2026-01-02',null,2,'ቀዝቃዛ',null,'Booking site'),('2026-01-02','C',3,null,'mixed',null);
alter table events drop column id, drop column description;
insert into events(date,event_name) values ('2026-02-01','Wedding'),('2026-02-01','Wedding'),('2026-02-02','Fair');
alter table staffing_rules drop constraint staffing_rules_department_key;
alter table pricing_rules drop constraint pricing_rules_room_type_key;
insert into staffing_rules(department,guest_ratio,min_staff) values ('Front desk',20,1),('F&B',10,2),('Maintenance',40,1),('Housekeeping',15,3),('Housekeeping',15,3);
insert into pricing_rules(room_type,base_rate) values ('Standard',3000),('Lake view',4000),('Standard',3000);
insert into staff(name,department) values ('X','f_b'),('Y','f_b');
insert into staff_schedule(staff_id,date,shift_start,shift_end,department) values (1,'2026-02-01','08:00','16:00','f_b'),(2,'2026-02-01','08:00','16:00','f_b');
alter table forecast_overrides add constraint one_a_day unique (date);
insert into forecast_overrides(date,new_prediction) values ('2026-02-01',40);
"""
UP = ("0001_baseline", "0002_accounts_and_columns", "0003_access_and_audit")


@pytest.fixture
def live_db():
    with new_db("livelike") as db:
        run(db, "migrations/0001_baseline.up")
        db.execute("drop schema baseline_undo cascade")
        db.execute(LIVE)
        yield db


def check(db):
    return {(r[0], r[1]): r[2] for r in rows(db, (ROOT / "scripts/check_schema.sql").read_text().strip().split(";")[0])}


def snapshot(db):
    """Every table with its columns, rules and rows."""
    out = {}
    for (table,) in rows(db, "select tablename from pg_tables where schemaname='public' order by 1"):
        columns = rows(db, f"select column_name,data_type,is_nullable from information_schema.columns where table_schema='public' and table_name='{table}' order by column_name")
        rules = rows(db, f"select indexdef from pg_indexes where schemaname='public' and tablename='{table}' order by 1")
        out[table] = (columns, rules, sorted(str(r[0]) for r in rows(db, f"select to_jsonb(t) from public.{table} t")))
    return out


def run(db, name):
    db.execute((ROOT / f"{name}.sql").read_text())


def rows(db, sql):
    return db.execute(sql).fetchall()


def test_messy_old_database(old_db):
    db = old_db
    report = {(r[0], r[1]) for r in rows(db, (ROOT / "scripts/check_schema.sql").read_text().strip().split(";")[0])}
    assert ("3 old rule", "staff: Enable read for all") in report and ("3 not known", "payroll") in report and ("3 not known", "open_door()") in report
    assert ("3 duplicates", "pricing_approvals 2026-01-01 S") in report

    run(db, "migrations/0002_accounts_and_columns.up")
    run(db, "migrations/0003_access_and_audit.up")
    assert [r[0] for r in rows(db, "select department from staff order by name")] == ["f_and_b", "front_desk", "ጽዳት", "ጥበቃ", "1st_aid", "housekeeping"]
    assert rows(db, "select department,guest_ratio,is_active from staffing_rules where is_active order by 1") == [("front_desk", 20, True), ("housekeeping", 15, True)]
    assert rows(db, "select date::text,new_prediction from forecast_overrides where is_current order by 1") == [("2026-01-01", 20), ("2026-01-02", 5)]
    assert rows(db, "select approved_count from staff_overrides where is_current") == [(2,)]
    assert rows(db, "select approved_price from pricing_approvals") == [(2,)]
    assert rows(db, "select policyname from pg_policies where policyname like '% %'") == []
    for name in ("staff", "payroll", "staff_summary", "feedback"):
        assert rows(db, f"select has_table_privilege('anon','{name}','select')") == [(False,)]
    assert rows(db, "select has_function_privilege('anon','open_door()','execute')") == [(False,)]
    db.execute("set role authenticated")
    assert rows(db, "select * from staff") == [] and db.execute("delete from feedback").rowcount == 0
    db.execute("reset role")
    db.execute("insert into notifications(user_id,type,title,message) values (gen_random_uuid(),'x','x','x')")


def test_messy_down_gives_the_old_rows_back(old_db):
    db = old_db
    tables = {"staff": "name,department", "pricing_approvals": "id,approved_price", "staffing_rules": "id,department,guest_ratio", "forecast_overrides": "id,new_prediction"}
    before = {t: rows(db, f"select {c} from {t} order by 1") for t, c in tables.items()}
    run(db, "migrations/0002_accounts_and_columns.up")
    db.execute("begin")
    db.execute((ROOT / "migrations/0002_accounts_and_columns.down.sql").read_text().replace("begin;", "", 1))
    assert {t: rows(db, f"select {c} from {t} order by 1") for t, c in tables.items()} == before


def test_live_shape_is_reported_and_repaired(live_db):
    db = live_db
    report = check(db)
    assert not [k for k in report if k[0] == "1 STOP"], report
    fixed = {k[1] for k in report if k[0] == "2 repaired by 0001"}
    assert fixed >= {"events.id", "events.description", "feedback.id", "feedback.comment", "staffing_rules (department)", "pricing_rules (room_type)"}
    assert "sentiment text" in report[("3 info", "guest_feedback columns")] and "Rows: 3" in report[("3 info", "guest_feedback columns")]
    source = rows(db, "select * from guest_feedback order by id")

    run(db, "migrations/0001_baseline.up")
    assert not [k for k in check(db) if k[0] < "3"], "nothing is left to repair"
    for role in ("anon", "authenticated"):
        assert rows(db, f"select has_table_privilege('{role}','feedback','select')") == [(False,)], "guest comments must not be open between two migrations"
    run(db, "migrations/0001_baseline.up")  # a second run changes nothing
    for name in UP[1:]:
        run(db, f"migrations/{name}.up")

    assert rows(db, "select date::text,guest_name,rating,comment,sentiment,source from feedback order by id") == [
        ("2026-01-01", "A", 5, "Good", "positive", "survey"),
        ("2026-01-02", None, 2, "ቀዝቃዛ", "negative", "admin"),
        ("2026-01-02", "C", 3, "", "neutral", "admin"),
    ]
    assert rows(db, "select * from guest_feedback order by id") == source
    assert rows(db, "select has_table_privilege('anon','guest_feedback','select')") == [(False,)]
    assert rows(db, "select count(distinct id),count(*) from events") == [(3, 3)]
    assert rows(db, "select department from staffing_rules where is_active order by 1") == [("f_and_b",), ("front_desk",), ("housekeeping",), ("maintenance",)]
    assert rows(db, "select room_type from pricing_rules order by 1") == [("Lake view",), ("Standard",)]
    # What the API does: save without duplicates, add an event, and keep the history of a day.
    db.execute("insert into pricing_rules(room_type,base_rate) values ('Standard',3500) on conflict (room_type) do update set base_rate=excluded.base_rate")
    db.execute("insert into staffing_rules(department,guest_ratio) values ('f_and_b',12) on conflict (department) do update set guest_ratio=excluded.guest_ratio")
    assert db.execute("insert into events(date,event_name,description) values ('2026-03-01','New','x') returning id").fetchone()[0] == 4
    db.execute("update forecast_overrides set is_current=false")
    db.execute("insert into forecast_overrides(date,new_prediction) values ('2026-02-01',50)")


def test_live_shape_comes_back_after_going_down(live_db):
    before = snapshot(live_db)
    for name in UP:
        run(live_db, f"migrations/{name}.up")
    for name in reversed(UP):
        # Roles belong to the whole server, and the main test database still uses this one.
        live_db.execute((ROOT / f"migrations/{name}.down.sql").read_text().replace("drop role trainer;", ""))
    after = snapshot(live_db)
    # 0002 says so in its own notes: the email of a message may stay empty.
    for table in ("notifications", "notification_preferences"):
        assert after.pop(table)[2] == before.pop(table)[2]
    assert after == before
    assert rows(live_db, "select 1 from pg_namespace where nspname in ('private','baseline_undo')") == []


@pytest.mark.parametrize(
    "change,reason",
    [
        ("insert into pricing_rules(room_type,base_rate) values ('Standard',9999)", 'different values for "Standard"'),
        ("alter table guest_feedback rename comment to message", "It has: "),
        ("update guest_feedback set date=null where id=1", "1 rows without a date"),
        ("update guest_feedback set rating=9 where id=1", "not from 1 to 5"),
        ("alter table events add column venue text not null default ''; alter table events alter venue drop default", "events.venue must always be filled"),
        ("delete from events; alter table events add unique (date)", "too strict"),
    ],
)
def test_0001_stops_and_changes_nothing_when_a_person_must_decide(live_db, change, reason):
    live_db.execute(change)
    before = snapshot(live_db)
    if "guest_feedback" not in change:
        assert [k for k in check(live_db) if k[0] == "1 STOP"], "the check must show the same reason first"
    with pytest.raises(psycopg.errors.RaiseException, match="Nothing was changed") as error:
        run(live_db, "migrations/0001_baseline.up")
    assert reason in str(error.value)
    live_db.execute("rollback")
    assert snapshot(live_db) == before
