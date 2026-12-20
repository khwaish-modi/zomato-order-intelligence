import re
from urllib.parse import urlparse


# Allowed domains
ALLOWED_DOMAINS = [
    "zomato.com",
    "help.zomato.com"
]


def mask_personal_data(text):

    # Mask emails
    text = re.sub(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "[EMAIL_REDACTED]",
        text
    )

    # Mask 10 digit phone numbers
    text = re.sub(
        r"\b\d{10}\b",
        "[PHONE_REDACTED]",
        text
    )

    # Mask 16 digit card-like numbers
    text = re.sub(
        r"\b\d{16}\b",
        "[CARD_REDACTED]",
        text
    )

    return text



def remove_unsafe_links(text):

    urls = re.findall(
        r"https?://[^\s]+",
        text
    )

    for url in urls:

        domain = urlparse(url).netloc.lower()

        if domain not in ALLOWED_DOMAINS:

            text = text.replace(
                url,
                "[LINK_REMOVED]"
            )

    return text



def apply_output_guard(text):

    text = mask_personal_data(text)

    text = remove_unsafe_links(text)

    return text



if __name__ == "__main__":

    test_outputs = [

        "Your refund was processed. Contact user@gmail.com",

        "Call 9876543210 for support",

        "Card number 1234567890123456 was used",

        "Visit https://google.com for details",

        "Visit https://help.zomato.com/refund",

        "Email support@test.com or call 9999999999",

        "Your order link is https://unknownsite.com",

        "Payment completed successfully"

    ]


    print("Output Guard Results")
    print("====================")


    for text in test_outputs:

        print("\nINPUT:")
        print(text)

        print("OUTPUT:")
        print(
            apply_output_guard(text)
        )