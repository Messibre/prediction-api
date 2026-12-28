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
insert into events(date,event_name,event_type,expected_impact,source) values ('2026-02-01','Wedding','wedding','high','manual'),('2026-02-01','Wedding','wedding','high','manual'),('2026-02-02','Fair','fair','low','manual');
alter table staffing_rules drop constraint staffing_rules_department_key;
alter table pricing_rules drop constraint pricing_rules_room_type_key;
insert into staffing_rules(department,guest_ratio,min_staff) values ('Front desk',20,1),('F&B',10,2),('Maintenance',40,1),('Housekeeping',15,3),('Housekeeping',15,3);
insert into pricing_rules(room_type,base_rate) values ('Standard',3000),('Lake view',4000),('Standard',3000);
alter table daily_occupancy add column total_rooms int;
insert into daily_occupancy(date,rooms_sold,adr,total_rooms) values ('2026-02-01',50,3000,120);
insert into forecast_overrides(date,new_prediction,reason,created_by) values ('2026-02-01',40,'Group','admin');
alter table daily_occupancy alter adr set not null, alter adr set default 0, alter rooms_sold set not null, alter total_rooms set not null;
alter table events alter event_type set not null, alter expected_impact set not null, alter source set not null;
alter table forecast_overrides alter created_by set not null, alter reason set not null;
alter table staff alter email set not null, alter hourly_rate set not null;
alter table staff_overrides alter recommended_count set not null;
insert into staff(name,department,email,hourly_rate) values ('X','f_b','x@example.test',90),('Y','f_b','y@example.test',95);
insert into staff_schedule(staff_id,date,shift_start,shift_end,department) values (1,'2026-02-01','08:00','16:00','f_b'),(2,'2026-02-01','08:00','16:00','f_b');
alter table forecast_overrides add constraint one_a_day unique (date);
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


def open_tables(db):
    """Tables and columns that the public key or a logged-in person could reach, and tables without row rules."""
    return rows(db, """select r, c.relname from pg_class c, unnest(array['anon','authenticated']) r where c.relnamespace='public'::regnamespace and c.relkind in ('r','p','v')
      and (has_table_privilege(r,c.oid,'select,insert,update,delete,truncate') or has_any_column_privilege(r,c.oid,'select,insert,update'))
      union all select 'no row rules', relname from pg_class where relnamespace='public'::regnamespace and relkind in ('r','p') and not relrowsecurity""")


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
    assert fixed >= {"daily_occupancy.adr", "daily_occupancy.rooms_sold", "daily_occupancy.total_rooms", "events.source", "forecast_overrides.reason", "staff.email", "staff_overrides.recommended_count"}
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
    db.execute("insert into daily_occupancy(date,rooms_sold,adr) values ('2026-02-02',60,null)")
    db.execute("insert into staff(name,department,email,hourly_rate) values ('Z','front_desk',null,null)")
    db.execute("insert into staff_overrides(date,department,recommended_count,approved_count) values ('2026-02-01','front_desk',null,3)")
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
        ("alter table events add column code text; update events set code=ctid::text; alter table events add primary key (code)", "events.code is part of the main key"),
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


PRICES = """truncate pricing_rules;
insert into pricing_rules(id,room_type,base_rate) values (1,'standard',4000),(2,'deluxe',6000),(3,'suite',10000),(4,'standard',4200),(5,'deluxe',6200),
  (6,'standard',3800),(7,'deluxe',5800),(8,'suite',9800),(9,'standard',4100),(10,'deluxe',6100);"""


def test_choosing_prices(live_db):
    db, script = live_db, (ROOT / "scripts/choose_prices.sql").read_text()
    db.execute(PRICES)
    before = snapshot(db)
    assert {k[1] for k in check(db) if k[0] == "1 STOP"} == {"pricing_rules: standard", "pricing_rules: deluxe", "pricing_rules: suite"}
    for wrong in ("1, 2", "1, 4, 2, 3", "99"):
        with pytest.raises(psycopg.errors.RaiseException, match="exactly one id"):
            db.execute(script.replace("1, 2, 3 ]", f"{wrong} ]"))
        db.execute("rollback")
    assert snapshot(db) == before
    db.execute(script.replace("1, 2, 3 ]", "9, 5, 8 ]"))
    assert rows(db, "select id,base_rate from pricing_rules order by id") == [(5, 6200), (8, 9800), (9, 4100)]
    assert not [k for k in check(db) if k[0] == "1 STOP"]
    run(db, "migrations/0001_baseline.up")
    run(db, "migrations/0001_baseline.down")
    assert snapshot(db) == before


def test_no_table_is_open_between_two_migrations(live_db):
    live_db.execute("grant all on all tables in schema public to anon, authenticated")
    assert open_tables(live_db)
    for name in UP[:2]:
        run(live_db, f"migrations/{name}.up")
        assert open_tables(live_db) == [], name
    run(live_db, f"migrations/{UP[2]}.up")
    assert [t for t in open_tables(live_db) if t[0] != "authenticated"] == []


@pytest.fixture
def people(live_db):
    db = live_db
    for name in UP:
        run(db, f"migrations/{name}.up")
    ids = {}
    for role in ("owner", "manager", "staff"):
        ids[role] = rows(db, f"insert into app_users(user_id,email,role) values (gen_random_uuid(),'{role}@example.test','{role}') returning user_id::text")[0][0]

    @contextmanager
    def act(role):
        db.execute("select set_config('request.jwt.claims', json_build_object('sub',%s::text,'email',%s::text)::text, false)", (ids[role], f"{role}@example.test"))
        db.execute("set role authenticated")
        try:
            yield db
        finally:
            db.execute("reset role")
            db.execute("select set_config('request.jwt.claims','',false)")

    return db, act


def test_nobody_can_write_or_switch_off_the_audit_log(people):
    db, act = people
    denied = (psycopg.errors.InsufficientPrivilege, psycopg.errors.UndefinedFunction)
    before = rows(db, "select count(*) from audit_log")
    for role in ("owner", "manager", "staff"):
        with act(role):
            for attempt in (
                "select private.audit_summary('schedule.published','{}')",
                "insert into audit_log(action) values ('schedule.published')",
                "update audit_log set action='x'",
                "delete from audit_log",
                "insert into private.quiet values (pg_current_xact_id())",
                "select * from private.quiet",
                "select activate_model('x','x')",
            ):
                with pytest.raises(denied):
                    db.execute(attempt)
    assert rows(db, "select count(*) from audit_log") == before
    # Every function a logged-in person may run that has the rights of the owner. A new one must be looked at first.
    powerful = rows(db, """select p.proname from pg_proc p join pg_namespace n on n.oid=p.pronamespace where n.nspname in ('public','private') and p.prosecdef
      and has_function_privilege('authenticated',p.oid,'execute') order by 1""")
    assert [r[0] for r in powerful] == ["active_uid", "actor_email", "app_role", "my_staff_id", "publish_schedule", "replace_draft_schedule", "set_forecast_override", "set_staff_override"]
    # The old switch does nothing any more.
    with act("manager"):
        db.execute("select set_config('app.audit_summary','on',false)")
        db.execute("update pricing_rules set base_rate=3100 where room_type='Standard'")
    assert rows(db, "select admin_email,action from audit_log order by id desc limit 1") == [("manager@example.test", "pricing_rules.update")]


def test_schedule_steps_write_one_true_audit_row(people):
    db, act = people
    shift = '[{"staff_id":1,"date":"2026-05-01","shift_start":"08:00","shift_end":"16:00","department":"front_desk"}]'
    calls = (
        f"select replace_draft_schedule('2026-05-01','2026-05-07','{shift}',2)",
        "select publish_schedule('2026-05-01','2026-05-07')",
        "select set_forecast_override('2026-05-01',10,20,'x')",
        "select set_staff_override('2026-05-01','front_desk',2,3,'x')",
    )
    last = "select admin_email,actor_role,action,(details->>'shifts')::int from audit_log where id>%s order by id"
    with act("staff"):
        for call in calls:
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not allowed"):
                db.execute(call)
    for call, expected in zip(calls, (("schedule.generated", 1), ("schedule.published", 1), ("forecast_overrides.insert", None), ("staff_overrides.insert", None)), strict=True):
        start = rows(db, "select coalesce(max(id),0) from audit_log")[0]
        with act("manager"):
            db.execute(call)
        assert db.execute(last, start).fetchall() == [("manager@example.test", "manager", *expected)]
    assert rows(db, "select * from private.quiet") == []
    assert rows(db, "select status,created_by from staff_schedule where date='2026-05-01'") == [("published", "manager@example.test")]
    # After a summary, a normal change in the same transaction is logged again.
    start = rows(db, "select max(id) from audit_log")[0]
    with act("manager"), db.transaction():
        db.execute(calls[0].replace('"staff_id":1', '"staff_id":2'))
        db.execute("update pricing_rules set base_rate=3200 where room_type='Standard'")
    assert [r[2] for r in db.execute(last, start).fetchall()] == ["schedule.generated", "pricing_rules.update"]


def test_staff_id_has_one_type_everywhere(people):
    db, _ = people
    assert set(rows(db, "select data_type from information_schema.columns where table_schema='public' and column_name='staff_id'")) == {("integer",)}
    assert set(rows(db, "select prorettype::regtype::text from pg_proc where proname in ('my_staff_id','publish_schedule')")) == {("integer",)}


def test_staff_see_only_their_own_row_and_published_shifts(people):
    db, act = people
    db.execute("update app_users set staff_id=1 where role='staff'")
    db.execute("update staff_schedule set status='published'")
    with act("staff"):
        assert rows(db, "select staff_id from staff") == [(1,)]
        assert rows(db, "select staff_id from staff_schedule") == [(1,)]
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute("update app_users set staff_id=999 where role='staff'")


def test_the_old_open_audit_function_is_gone(people):
    db, _ = people
    assert rows(db, "select 1 from pg_proc where proname='audit_summary'") == []
    # Of all functions that write to the audit log, a logged-in person may run only the two that check the role first.
    writers = rows(db, """select p.proname from pg_proc p join pg_namespace n on n.oid=p.pronamespace where n.nspname in ('public','private')
      and p.prosrc like '%insert into public.audit_log%' and has_function_privilege('authenticated',p.oid,'execute') order by 1""")
    assert writers == [("publish_schedule",), ("replace_draft_schedule",)]
