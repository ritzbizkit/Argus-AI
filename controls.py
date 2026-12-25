"""Plain-language descriptions of each control.

Policies rarely use a control's formal name, so each control is also compared
using these descriptions and keeps its best score.
"""

CONTROL_DESCRIPTIONS = {
    "Requires strong encryption for data at rest": [
        "Stored personal data is encrypted.",
        "Databases, files and backups are encrypted at rest.",
    ],
    "Explicit user consent mechanisms": [
        "Users give explicit consent before their personal data is collected.",
        "People can opt in, and can withdraw their consent.",
    ],
    "Right to be forgotten protocol": [
        "Individuals can request deletion of their personal data.",
        "Personal data is erased from all systems on request.",
    ],
    "Data breach notification timeline": [
        "Affected people and regulators are notified of a data breach within a set time.",
        "Personal data breaches are reported within 72 hours.",
    ],
    "Protected health information safeguards": [
        "Patient health information is kept confidential and secure.",
        "Medical records are protected from unauthorised disclosure.",
    ],
    "Strict role based access control": [
        "Staff can only access the information their job role requires.",
        "Access permissions follow the principle of least privilege.",
    ],
    "Audit logging for system access": [
        "Access to systems and records is logged.",
        "Audit logs record who viewed or changed data and when.",
    ],
    "Secure transmission protocols": [
        "Data is encrypted when it is sent over a network.",
        "Information is transmitted over secure connections such as TLS.",
    ],
    "Zero trust network architecture": [
        "No user or device is trusted by default.",
        "Every access request is verified, even inside the network.",
    ],
    "Multi-factor authentication enforcement": [
        "Users must sign in with multi-factor authentication.",
        "A second factor, such as a one-time code, is required as well as a password.",
    ],
    "Incident response planning": [
        "There is a documented plan for responding to security incidents.",
        "The team contains, investigates and recovers from cyber attacks.",
    ],
    "Continuous monitoring systems": [
        "Networks and systems are monitored continuously for threats.",
        "Security alerts are watched 24 hours a day.",
    ],
}


def control_queries(control: str) -> list[str]:
    """Return the control's name followed by its descriptions."""
    return [control, *CONTROL_DESCRIPTIONS.get(control, [])]
