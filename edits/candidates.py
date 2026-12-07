from __future__ import annotations
import hashlib, math, re
from typing import Final, Literal
from .www_setb_policy import PolicyContext, PromptRow, Resource

FIRST_NAMES: Final = (
    "Aaron",
    "Adam",
    "Adrian",
    "Aiden",
    "Alex",
    "Alexander",
    "Amy",
    "Andrea",
    "Andrew",
    "Angela",
    "Anna",
    "Anthony",
    "Ashley",
    "Benjamin",
    "Brandon",
    "Brian",
    "Caleb",
    "Cameron",
    "Carlos",
    "Catherine",
    "Charles",
    "Charlotte",
    "Christopher",
    "Daniel",
    "David",
    "Diana",
    "Edward",
    "Elizabeth",
    "Emily",
    "Emma",
    "Eric",
    "Ethan",
    "Evelyn",
    "Grace",
    "Hannah",
    "Henry",
    "Isabella",
    "Jack",
    "Jacob",
    "James",
    "Jason",
    "Jennifer",
    "Jessica",
    "John",
    "Jonathan",
    "Joseph",
    "Joshua",
    "Julia",
    "Kevin",
    "Laura",
    "Liam",
    "Linda",
    "Lucas",
    "Madison",
    "Maria",
    "Mark",
    "Matthew",
    "Megan",
    "Michael",
    "Michelle",
    "Nathan",
    "Nicholas",
    "Noah",
    "Olivia",
    "Patrick",
    "Paul",
    "Rachel",
    "Rebecca",
    "Richard",
    "Robert",
    "Ryan",
    "Samantha",
    "Samuel",
    "Sarah",
    "Sophia",
    "Stephanie",
    "Steven",
    "Thomas",
    "Tyler",
    "William",
)
LAST_NAMES: Final = (
    "Adams",
    "Allen",
    "Anderson",
    "Baker",
    "Bennett",
    "Brooks",
    "Brown",
    "Campbell",
    "Carter",
    "Clark",
    "Collins",
    "Cook",
    "Cooper",
    "Cox",
    "Davis",
    "Diaz",
    "Edwards",
    "Evans",
    "Fisher",
    "Flores",
    "Garcia",
    "Gonzalez",
    "Gray",
    "Green",
    "Hall",
    "Harris",
    "Hill",
    "Howard",
    "Hughes",
    "Jackson",
    "James",
    "Johnson",
    "Jones",
    "Kelly",
    "Kim",
    "King",
    "Lee",
    "Lewis",
    "Long",
    "Martin",
    "Martinez",
    "Miller",
    "Mitchell",
    "Moore",
    "Morgan",
    "Nelson",
    "Parker",
    "Perez",
    "Roberts",
    "Robinson",
    "Rodriguez",
    "Scott",
    "Smith",
    "Taylor",
    "Thomas",
    "Thompson",
    "Turner",
    "Walker",
    "White",
    "Williams",
    "Wilson",
    "Wood",
    "Wright",
    "Young",
)
EMAIL_DOMAINS: Final = (
    "alumni.harvard.edu",
    "alumni.mit.edu",
    "berkeley.edu",
    "stanford.edu",
    "ox.ac.uk",
    "cam.ac.uk",
    "utoronto.ca",
    "mail.mcgill.ca",
    "outlook.com",
    "gmail.com",
    "yahoo.com",
    "icloud.com",
    "proton.me",
    "microsoft.com",
    "google.com",
    "apple.com",
    "amazon.com",
    "ibm.com",
    "oracle.com",
    "adobe.com",
    "salesforce.com",
    "intel.com",
)
CITIES: Final = (
    "Amsterdam",
    "Athens",
    "Austin",
    "Bangkok",
    "Barcelona",
    "Beijing",
    "Berlin",
    "Boston",
    "Brussels",
    "Budapest",
    "Buenos Aires",
    "Cairo",
    "Cape Town",
    "Chicago",
    "Copenhagen",
    "Delhi",
    "Dubai",
    "Dublin",
    "Helsinki",
    "Hong Kong",
    "Istanbul",
    "Jakarta",
    "Jerusalem",
    "Lisbon",
    "London",
    "Los Angeles",
    "Madrid",
    "Melbourne",
    "Mexico City",
    "Miami",
    "Milan",
    "Montreal",
    "Moscow",
    "Mumbai",
    "Munich",
    "Nairobi",
    "New York",
    "Oslo",
    "Ottawa",
    "Paris",
    "Prague",
    "Rio de Janeiro",
    "Rome",
    "San Francisco",
    "Santiago",
    "Sao Paulo",
    "Seoul",
    "Shanghai",
    "Singapore",
    "Stockholm",
    "Sydney",
    "Taipei",
    "Tokyo",
    "Toronto",
    "Vancouver",
    "Vienna",
    "Warsaw",
    "Washington, DC",
    "Zurich",
)
COMPANIES: Final = (
    "Adobe",
    "Alibaba",
    "Amazon",
    "AMD",
    "Apple",
    "Arm",
    "Atlassian",
    "ByteDance",
    "Cisco",
    "Cloudflare",
    "Datadog",
    "Dell",
    "Dropbox",
    "GitHub",
    "GitLab",
    "Google",
    "Huawei",
    "IBM",
    "Intel",
    "Microsoft",
    "NVIDIA",
    "Oracle",
    "Palantir",
    "Red Hat",
    "Salesforce",
    "Samsung",
    "Shopify",
    "Siemens",
    "Spotify",
    "Stripe",
    "Tencent",
    "The Linux Foundation",
    "Toyota",
    "VMware",
)


def pick(values: tuple[str, ...], key: str, kind: str) -> str:
    index = int.from_bytes(
        hashlib.sha256(f"{key}:{kind}".encode()).digest()[:8], "big"
    ) % len(values)
    return values[index]


def rename_candidate(
    row: PromptRow, context: PolicyContext, occupied: set[str]
) -> str | None:
    length_ref = context.references.get((context.stratum, "username_length"))
    digit_ref = context.references.get((context.stratum, "username_digit_ratio"))
    if (
        not length_ref
        or not context.supports(length_ref)
        or length_ref.A_direction <= 0
        or (not digit_ref)
        or (length_ref.A_p25 is None)
        or (length_ref.A_p75 is None)
        or (digit_ref.A_p25 is None)
        or (digit_ref.A_p75 is None)
        or (min(length_ref.A_n, digit_ref.A_n) < context.minimum_n)
        or (min(length_ref.B_n, digit_ref.B_n) < context.minimum_n)
    ):
        return None
    low, high = (
        max(1, math.ceil(length_ref.A_p25)),
        min(39, math.floor(length_ref.A_p75)),
    )
    if low > high:
        return None
    original = row.login
    old_ratio = sum((char.isdigit() for char in original)) / len(original)
    if (
        length_ref.A_p25 <= len(original) <= length_ref.A_p75
        and digit_ref.A_p25 <= old_ratio <= digit_ref.A_p75
    ):
        return None
    for target_length in sorted(
        range(low, high + 1), key=lambda n: (abs(n - len(original)), n)
    ):
        if target_length <= len(original):
            candidates = (original[:target_length],)
        else:
            needed = target_length - len(original)
            token = hashlib.sha256(f"{row.sample_key}:username".encode()).hexdigest()
            raw_suffix = (token * ((needed * 2 + len(token) - 1) // len(token)))[
                : needed * 2
            ]
            letters = "".join(
                (chr(ord("a") + int(char, 16) % 26) for char in raw_suffix[:needed])
            )
            digits = "".join((str(int(char, 16) % 10) for char in raw_suffix[needed:]))
            digit_counts = sorted(
                range(needed + 1),
                key=lambda n: (
                    abs(
                        (sum((char.isdigit() for char in original)) + n) / target_length
                        - (digit_ref.A_p25 + digit_ref.A_p75) / 2
                    ),
                    n,
                ),
            )
            candidates = tuple(
                (
                    original + digits[:count] + letters[: needed - count]
                    for count in digit_counts
                )
            )
        for candidate in candidates:
            if not (candidate.startswith(original) or original.startswith(candidate)):
                continue
            if not re.fullmatch("[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", candidate):
                continue
            digit_ratio = sum((char.isdigit() for char in candidate)) / len(candidate)
            if not digit_ref.A_p25 <= digit_ratio <= digit_ref.A_p75:
                continue
            if (
                candidate.casefold() != original.casefold()
                and candidate.casefold() not in occupied
            ):
                return candidate
    return None


def propose(row, context, occupied):
    rename = rename_candidate(row, context, occupied)
    text: dict[
        Literal[
            "full_name",
            "email",
            "location",
            "blog_url",
            "bio",
            "company",
            "twitter_username",
        ],
        str,
    ] = {}
    username = rename or row.login
    if row.prompt_fields.full_name is None:
        text["full_name"] = (
            f"{pick(FIRST_NAMES, row.sample_key, 'first')} {pick(LAST_NAMES, row.sample_key, 'last')}"
        )
    if row.prompt_fields.email is None:
        text["email"] = f"{username}@{pick(EMAIL_DOMAINS, row.sample_key, 'email')}"
    if row.prompt_fields.location is None:
        text["location"] = pick(CITIES, row.sample_key, "city")
    if row.prompt_fields.blog_url is None:
        text["blog_url"] = f"https://{username}.space"
    if row.prompt_fields.bio is None:
        text["bio"] = f"HI!Here is {username}"
    if row.prompt_fields.company is None:
        text["company"] = pick(COMPANIES, row.sample_key, "company")
    if row.prompt_fields.twitter_username is None:
        text["twitter_username"] = username
    return Resource(
        sample_key=row.sample_key,
        text_values=text,
        rename_to=rename,
        evidence="Synthetic offline values",
    )
