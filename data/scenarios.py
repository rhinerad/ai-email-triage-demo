"""Hand-written seeds for the SAMPLE DATA. A local model turns each seed into a realistic email.

Every person, address, phone number and invoice number in the dataset is made up. The "tricky" seeds are
emails that are easy to put in the wrong pile, so the scores aren't inflated by easy cases.
"""

SCENARIOS = {
    "urgent_job": [
        "pipe burst under the kitchen sink, water spreading across the floor",
        "water heater leaking from the bottom, puddle growing in the garage",
        "basement floor drain backing up with sewage",
        "toilet overflowing and won't stop, water going into the hallway",
        "no water at all in the house since this morning",
        "smell of gas near the water heater closet",
        "ceiling dripping from the upstairs bathroom",
        "frozen pipe split on an outside wall, spraying water",
        "restaurant kitchen grease trap overflowing during dinner service",
        "rental unit tenant reports water coming through the light fixture",
        "main line backup, every drain in the house gurgling and backing up",
        "no hot water and an elderly parent lives in the home",
        # tricky
        "very calm, polite tone that buries a real leak in the second paragraph",
        "starts by asking about a quote for a new faucet, then mentions the old one is spraying water right now",
        "short text-message style email with no greeting, just 'water everywhere help'",
    ],
    "quote_request": [
        "wants a price to replace a 40-gallon water heater with a tankless one",
        "bathroom remodel next spring, needs new shower valve and vanity plumbing",
        "wants an estimate to re-pipe an older house from galvanized to PEX",
        "adding a dishwasher and a fridge water line in a kitchen remodel",
        "small business owner wants a quote for a backflow preventer test",
        "landlord wants pricing for annual drain cleaning across three units",
        "wants to install a water softener",
        "asks what it costs to move a washing machine hookup to the garage",
        "new construction addition needs rough-in plumbing for a half bath",
        "wants an outdoor hose bib and a utility sink added",
        # tricky
        "uses the word 'urgent' because they want the quote quickly before a closing date, but nothing is broken",
        "mentions a slow drain that has been slightly slow for months and wants a price to fix it sometime",
        "asks for a quote after a different company already fixed an emergency last week",
    ],
    "billing": [
        "invoice total looks higher than the estimate they were given",
        "paid by card but still got a past-due notice",
        "wants a receipt for an insurance claim",
        "charged twice for the same visit",
        "asks whether they can pay the invoice in two parts",
        "property manager needs invoices addressed to the company, not the tenant",
        "asks what the trip charge on the invoice is for",
        "wants to update the card on file for monthly maintenance",
        # tricky
        "angry about the bill for last month's burst pipe repair; the leak itself is fixed now",
        "mentions 'emergency' because the invoice line says emergency rate, asks why",
        "asks for a refund because they think the repair took too long",
    ],
    "spam": [
        "SEO agency promising first page on Google for plumbing searches",
        "lead-generation service offering 'exclusive plumbing leads' for a monthly fee",
        "fake invoice from an unknown supplier with a link to 'view payment'",
        "notice that the company's email account will be suspended unless they log in at a link",
        "crypto investment opportunity",
        "you've won a gift card, claim it now",
        "offshore web design and app development pitch",
        "business loan pre-approval offer",
        # tricky
        "subject line 'URGENT: water damage claim' that turns out to be a lead-generation pitch",
        "pretends to be a customer asking for a quote, but asks the company to click a link to see 'project details'",
        "fake 'past due' notice demanding payment by gift card",
    ],
}

STYLES = [
    "short and to the point",
    "long and chatty, with a little backstory",
    "stressed and in a hurry, a few typos",
    "formal, like a property manager writing for work",
    "older customer, very polite, full sentences",
    "English is their second language, simple wording",
    "annoyed, a bit blunt",
    "written on a phone, lowercase, minimal punctuation",
]
