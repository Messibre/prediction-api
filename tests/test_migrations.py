"""The migrations on an old, messy database: open rules, duplicates, empty values and mixed department names."""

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


@pytest.fixture
def old_db():
    base = f"postgres://postgres:postgres@localhost:{PORT}"
    with psycopg.connect(f"{base}/postgres", autocommit=True) as admin:
        admin.execute("drop database if exists messy with (force)")
        admin.execute("create database messy template template0")
        with psycopg.connect(f"{base}/messy", autocommit=True) as db:
            run(db, "migrations/0001_baseline.up")
            db.execute(MESS)
            yield db
        admin.execute("drop database messy with (force)")


def run(db, name):
    db.execute((ROOT / f"{name}.sql").read_text())


def rows(db, sql):
    return db.execute(sql).fetchall()


def test_messy_old_database(old_db):
    db = old_db
    report = {(r[0], r[1]) for r in rows(db, (ROOT / "scripts/check_schema.sql").read_text().strip().split(";")[0])}
    assert ("old rule", "staff: Enable read for all") in report and ("not known", "payroll") in report and ("not known", "open_door()") in report
    assert ("unique rule", "pricing_approvals (date,room_type)") in report or ("duplicates", "pricing_approvals 2026-01-01 S") in report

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
