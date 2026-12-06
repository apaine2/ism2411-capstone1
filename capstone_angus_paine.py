import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "data/capstone_it_helpdesk.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

#  2. CLEAN 

# Standardize column names so they are easier to work with
df.columns = (
    df.columns
      .str.lower()
      .str.strip()
      .str.replace(" ", "_")
)

# Convert opened_date to a real date.
# Invalid dates are turned into NaT.
df["opened_date"] = pd.to_datetime(
    df["opened_date"],
    errors="coerce",
    format="mixed"
)

# Drop rows where the opened date cannot be used.
# We need a valid date for weekday and seasonal analysis.
df = df.dropna(subset=["opened_date"])

# Clean billed_amount by removing dollar signs and commas.
# Negative values are kept because they represent client credits.
df["billed_amount"] = (
    df["billed_amount"]
      .str.replace("$", "", regex=False)
      .str.replace(",", "", regex=False)
)

df["billed_amount"] = pd.to_numeric(
    df["billed_amount"],
    errors="coerce"
)

# Clean category names by fixing spaces and capitalization first.
df["category"] = df["category"].str.strip().str.title()

# Fix known misspellings found in the dataset.
df["category"] = df["category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})

# Fill missing support channels with Unknown so valid tickets are not lost.
df["channel"] = df["channel"].fillna("Unknown")

# Leave missing satisfaction values blank.
# A blank means the client skipped the survey, so filling it would create fake data.

# Remove the impossible resolution time placeholder.
df = df[df["resolution_hours"] != 9999]

# Remove exact duplicate rows.
df = df.drop_duplicates()

print("\nClean shape:", df.shape)
print(df.isnull().sum())
print(df["category"].value_counts())

# 3. DERIVED COLUMNS 

# Create date-based columns for later analysis.
df["day_of_week"] = df["opened_date"].dt.day_name()
df["month"] = df["opened_date"].dt.month
df["month_name"] = df["opened_date"].dt.month_name()

# Create deadline values for High and Critical tickets.
df["deadline_hours"] = pd.NA

df.loc[df["priority"] == "High", "deadline_hours"] = 8
df.loc[df["priority"] == "Critical", "deadline_hours"] = 4

# Mark whether a High or Critical ticket missed its deadline.
df["missed_deadline"] = False

deadline_mask = df["priority"].isin(["High", "Critical"])

df.loc[deadline_mask, "missed_deadline"] = (
    df.loc[deadline_mask, "resolution_hours"] >
    df.loc[deadline_mask, "deadline_hours"].astype(float)
)

# Save the cleaned dataset.
df.to_csv("data/clean_data.csv", index=False)

print("\nClean data saved to data/clean_data.csv")

#  4. BUSINESS QUESTION 1 
# Which ticket types take longest, and which miss their deadline most?

# Average resolution time by ticket category
avg_resolution = (
    df.groupby("category")["resolution_hours"]
      .mean()
      .sort_values(ascending=False)
)

print("\nAverage resolution hours by category:")
print(avg_resolution)

# Save chart
plt.figure(figsize=(10, 6))
avg_resolution.plot(kind="bar")

plt.title("Average Resolution Time by Ticket Category")
plt.xlabel("Ticket Category")
plt.ylabel("Average Resolution Hours")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "charts/average_resolution_by_category.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Deadline miss rate by category for High and Critical tickets only
deadline_tickets = df[df["priority"].isin(["High", "Critical"])]

miss_rate = (
    deadline_tickets.groupby("category")["missed_deadline"]
    .mean()
    .sort_values(ascending=False) * 100
)

print("\nDeadline miss rate by category (%):")
print(miss_rate)

plt.figure(figsize=(10, 6))
miss_rate.plot(kind="bar")

plt.title("Deadline Miss Rate by Ticket Category")
plt.xlabel("Ticket Category")
plt.ylabel("Missed Deadline Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "charts/deadline_miss_rate_by_category.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 5. BUSINESS QUESTION 2 
# Which support channel has the happiest clients?

avg_satisfaction = (
    df.groupby("channel")["satisfaction"]
      .mean()
      .sort_values(ascending=False)
)

print("\nAverage satisfaction by support channel:")
print(avg_satisfaction)

plt.figure(figsize=(8, 5))
avg_satisfaction.plot(kind="bar")

plt.title("Average Client Satisfaction by Support Channel")
plt.xlabel("Support Channel")
plt.ylabel("Average Satisfaction Score")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/average_satisfaction_by_channel.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 6. BUSINESS QUESTION 3
# Which day of the week is busiest, and did anything unusual happen in the fall?

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

tickets_by_day = (
    df["day_of_week"]
      .value_counts()
      .reindex(day_order)
)

print("\nTickets by day of week:")
print(tickets_by_day)

plt.figure(figsize=(9, 5))
tickets_by_day.plot(kind="bar")

plt.title("Number of Help Desk Tickets by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "charts/tickets_by_day_of_week.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Fall analysis: September, October, and November
fall_tickets = df[df["month"].isin([9, 10, 11])]

tickets_by_month = (
    df.groupby("month_name")
      .size()
)

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

tickets_by_month = tickets_by_month.reindex(month_order)

print("\nTickets by month:")
print(tickets_by_month)

print("\nFall ticket count:")
print(len(fall_tickets))

plt.figure(figsize=(11, 5))
tickets_by_month.plot(kind="bar")

plt.title("Help Desk Ticket Volume by Month")
plt.xlabel("Month")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "charts/tickets_by_month.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()