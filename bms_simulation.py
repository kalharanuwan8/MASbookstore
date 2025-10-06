from owlready2 import (
    get_ontology, Thing, ObjectProperty, DataProperty, FunctionalProperty, Imp
)
from owlready2.reasoning import sync_reasoner_pellet
import owlready2
from mesa import Agent, Model
from mesa.datacollection import DataCollector
import random
import time

print("Libraries imported successfully!")

# ---------------------------
# Ontology setup
# ---------------------------
ONTO_URI = "http://www.bookstore.org/ontology.owl"
onto = get_ontology(ONTO_URI)

with onto:
    # Classes
    class Book(Thing):
        pass

    class Customer(Thing):
        pass

    class Employee(Thing):
        pass

    class Order(Thing):
        pass

    class Inventory(Thing):
        pass

    # Object properties
    class Purchases(ObjectProperty):
        domain = [Customer]
        range = [Book]

    class WorksAt(ObjectProperty):
        domain = [Employee]
        range = [Inventory]

    class ContainsBook(ObjectProperty):
        domain = [Order]
        range = [Book]

    class HasBook(ObjectProperty):
        domain = [Inventory]
        range = [Book]

    # Data properties (Functional -> single valued)
    class HasTitle(DataProperty, FunctionalProperty):
        domain = [Book]
        range = [str]

    class HasAuthor(DataProperty, FunctionalProperty):
        domain = [Book]
        range = [str]

    class HasGenre(DataProperty, FunctionalProperty):
        domain = [Book]
        range = [str]

    class HasPrice(DataProperty, FunctionalProperty):
        domain = [Book]
        range = [float]

    class AvailableQuantity(DataProperty, FunctionalProperty):
        domain = [Book]
        range = [int]

    class HasCustomerID(DataProperty, FunctionalProperty):
        domain = [Customer]
        range = [str]

    class HasName(DataProperty, FunctionalProperty):
        domain = [Customer, Employee]
        range = [str]

    class HasEmployeeID(DataProperty, FunctionalProperty):
        domain = [Employee]
        range = [str]

    class HasOrderID(DataProperty, FunctionalProperty):
        domain = [Order]
        range = [str]

    class OrderDate(DataProperty, FunctionalProperty):
        domain = [Order]
        range = [str]

    class InventoryCapacity(DataProperty, FunctionalProperty):
        domain = [Inventory]
        range = [int]

    class LowStockThreshold(DataProperty, FunctionalProperty):
        domain = [Inventory]
        range = [int]

    # Auxiliary classes for inference examples
    class LowStockBook(Book):
        """A book inferred to be low-stock after reasoning."""
        pass

    class BestSellingBook(Book):
        """A book inferred as best-selling (example)."""
        pass

    
    # Rule: If inventory contains a book AND book quantity < inventory threshold -> LowStockBook(book)
    rule_low_stock = Imp()
    rule_low_stock.set_as_rule(
        "Inventory(?inv), HasBook(?inv, ?book), "
        "AvailableQuantity(?book, ?qty), LowStockThreshold(?inv, ?threshold), "
        "lessThan(?qty, ?threshold) -> LowStockBook(?book)"
    )

    # Rule: If a Customer purchases a Book then infer BestSellingBook(book).
    rule_popular = Imp()
    rule_popular.set_as_rule(
        "Customer(?c), Purchases(?c, ?book) -> BestSellingBook(?book)"
    )

print("Ontology classes, properties, and SWRL rules defined successfully!")

# ---------------------------
# Message bus
# ---------------------------
class MessageBus:
    def __init__(self):
        self.queue = []

    def send(self, message: dict):
        self.queue.append(message)

    def fetch_for(self, target_name: str):
        matches = []
        remaining = []
        for m in self.queue:
            tgt = m.get("target")
            if tgt is None or tgt == target_name:
                matches.append(m)
            else:
                remaining.append(m)
        self.queue = remaining
        return matches

    def fetch_all(self):
        q = self.queue[:]
        self.queue.clear()
        return q

# ---------------------------
# Agents
# ---------------------------
class BookAgent(Agent):
    def __init__(self, unique_id, model, book_onto):
        super().__init__(unique_id, model)
        self.book_onto = book_onto
        self.sales_count = 0

    def step(self):
        msgs = self.model.msg_bus.fetch_for(self.book_onto.name)
        for m in msgs:
            if m["type"] == "report_sale":
                self.sales_count += 1
            if m["type"] == "adjust_price":
                new_price = m.get("payload", {}).get("new_price")
                if new_price is not None:
                    old = self.book_onto.HasPrice
                    self.book_onto.HasPrice = float(new_price)
                    print(f"[BookAgent:{self.book_onto.HasTitle}] price {old} -> {self.book_onto.HasPrice}")

        if self.sales_count >= 3:
            old = self.book_onto.HasPrice
            self.book_onto.HasPrice = round(self.book_onto.HasPrice * 1.02, 2)
            print(f"[BookAgent:{self.book_onto.HasTitle}] demand high, price bumped {old} -> {self.book_onto.HasPrice}")
            self.sales_count = 0
        else:
            if self.book_onto.AvailableQuantity > 20 and self.book_onto.HasPrice > 1:
                old = self.book_onto.HasPrice
                self.book_onto.HasPrice = round(self.book_onto.HasPrice * 0.995, 2)
                if old != self.book_onto.HasPrice:
                    print(f"[BookAgent:{self.book_onto.HasTitle}] overstock discount {old} -> {self.book_onto.HasPrice}")


class CustomerAgent(Agent):
    def __init__(self, unique_id, model, customer_onto):
        super().__init__(unique_id, model)
        self.customer_onto = customer_onto
        self.money = 100.0

    def step(self):
        _msgs = self.model.msg_bus.fetch_for(self.customer_onto.name)

        if random.random() >= 0.7:
            return

        available = [b for b in self.model.available_books if b.AvailableQuantity > 0]
        if not available:
            self.model.msg_bus.send({
                "type": "restock_request",
                "sender": self.customer_onto.name,
                "target": None,
                "payload": {"reason": "no_stock"}
            })
            print(f"[Customer:{self.customer_onto.HasName}] found no books and requested restock.")
            return

        choice = random.choice(available)
        if self.money >= choice.HasPrice and random.random() < 0.6:
            choice.AvailableQuantity = max(0, choice.AvailableQuantity - 1)
            self.money -= choice.HasPrice
            self.customer_onto.Purchases.append(choice)
            self.model.msg_bus.send({
                "type": "report_sale",
                "sender": self.customer_onto.name,
                "target": choice.name,
                "payload": {"buyer": self.customer_onto.name}
            })
            print(f"[Customer:{self.customer_onto.HasName}] bought '{choice.HasTitle}' for Rs.{choice.HasPrice:.2f}. Remaining {choice.AvailableQuantity}")
            if choice.AvailableQuantity < self.model.main_inventory.LowStockThreshold:
                self.model.msg_bus.send({
                    "type": "restock_request",
                    "sender": self.customer_onto.name,
                    "target": None,
                    "payload": {"book": choice.name, "current": choice.AvailableQuantity}
                })
        else:
            if self.money < choice.HasPrice and random.random() < 0.2:
                suggested = round(max(1.0, choice.HasPrice * 0.95), 2)
                self.model.msg_bus.send({
                    "type": "adjust_price_request",
                    "sender": self.customer_onto.name,
                    "target": choice.name,
                    "payload": {"suggested": suggested}
                })
                print(f"[Customer:{self.customer_onto.HasName}] can't afford '{choice.HasTitle}', suggested price {suggested}")


class EmployeeAgent(Agent):
    def __init__(self, unique_id, model, employee_onto):
        super().__init__(unique_id, model)
        self.employee_onto = employee_onto

    def step(self):
        msgs = self.model.msg_bus.fetch_for(self.employee_onto.name)
        broadcast = self.model.msg_bus.fetch_all()
        msgs.extend([m for m in broadcast if m.get("target") is None])

        restock_targets = set()
        for m in msgs:
            if m["type"] == "restock_request":
                bname = m.get("payload", {}).get("book")
                if bname:
                    restock_targets.add(bname)
                else:
                    for b in self.model.available_books:
                        if b.AvailableQuantity < self.model.main_inventory.LowStockThreshold:
                            restock_targets.add(b.name)
            if m["type"] == "adjust_price_request":
                target = m.get("target")
                suggested = m.get("payload", {}).get("suggested")
                book = self.model.book_by_name(target)
                if book and suggested < book.HasPrice:
                    self.model.msg_bus.send({
                        "type": "adjust_price",
                        "sender": self.employee_onto.name,
                        "target": target,
                        "payload": {"new_price": suggested}
                    })

        for bname in restock_targets:
            book = self.model.book_by_name(bname)
            if book:
                amt = max(10, int(self.model.main_inventory.InventoryCapacity // 20))
                pre = book.AvailableQuantity
                book.AvailableQuantity = pre + amt
                print(f"[Employee:{self.employee_onto.HasName}] restocked '{book.HasTitle}' from {pre} -> {book.AvailableQuantity}")
                self.model.msg_bus.send({
                    "type": "restock_done",
                    "sender": self.employee_onto.name,
                    "target": book.name,
                    "payload": {"new": book.AvailableQuantity}
                })


# ---------------------------
# Model
# ---------------------------
class BookstoreModel(Model):
    def __init__(self, num_customers=5, num_employees=1, seed=None):
        super().__init__(seed=seed)
        self.num_customers = num_customers
        self.num_employees = num_employees
        self.msg_bus = MessageBus()

        with onto:
            self.main_inventory = Inventory("MainInventory")
            self.main_inventory.InventoryCapacity = 1000
            self.main_inventory.LowStockThreshold = 5

            book_data = [
                ("The Hobbit", "J.R.R. Tolkien", "Fantasy", 15.99, 8),
                ("1984", "George Orwell", "Dystopian", 12.50, 6),
                ("Pride and Prejudice", "Jane Austen", "Romance", 9.75, 10),
                ("Dune", "Frank Herbert", "Sci-Fi", 18.00, 3),
                ("Cosmos", "Carl Sagan", "Science", 20.00, 12)
            ]

            self.available_books = []
            for i, (title, author, genre, price, qty) in enumerate(book_data, start=1):
                b = Book(f"Book_{i}")
                b.HasTitle = title
                b.HasAuthor = author
                b.HasGenre = genre
                b.HasPrice = float(price)
                b.AvailableQuantity = int(qty)
                self.main_inventory.HasBook.append(b)
                self.available_books.append(b)
                print(f"Initialized ontology Book: '{b.HasTitle}' qty={b.AvailableQuantity} price={b.HasPrice}")

        self.agent_list = []

        for i, b in enumerate(self.available_books, start=1):
            unique_id = f"book_{i}"
            ba = BookAgent(unique_id, self, b)
            self.agent_list.append(ba)

        for i in range(1, self.num_customers + 1):
            with onto:
                c = Customer(f"Customer_Onto_{i}")
                c.HasName = f"Customer {i}"
                c.HasCustomerID = f"C{i}"
            unique_id = f"customer_{i}"
            ca = CustomerAgent(unique_id, self, c)
            self.agent_list.append(ca)

        for i in range(1, self.num_employees + 1):
            with onto:
                e = Employee(f"Employee_Onto_{i}")
                e.HasName = f"Employee {i}"
                e.HasEmployeeID = f"E{i}"
                e.WorksAt.append(self.main_inventory)
            unique_id = f"employee_{i}"
            ea = EmployeeAgent(unique_id, self, e)
            self.agent_list.append(ea)

        self.datacollector = DataCollector(
            model_reporters={
                "TotalBooksAvailable": lambda m: sum(b.AvailableQuantity for b in m.available_books)
            },
            agent_reporters={}
        )
        self.datacollector.collect(self)
        self._steps = 0

    def book_by_name(self, name):
        for b in self.available_books:
            if b.name == name:
                return b
        return None

    def step(self):
        random.shuffle(self.agent_list)
        for a in self.agent_list:
            try:
                a.step()
            except Exception as e:
                print(f"Error in agent {getattr(a, 'unique_id', str(a))} step(): {e}")
        self._steps += 1
        self.datacollector.collect(self)
        print(f"[Model] End of step {self._steps} - Total books available: {sum(b.AvailableQuantity for b in self.available_books)}")


# ---------------------------
# Runner (with safe reasoner invocation)
# ---------------------------
if __name__ == "__main__":
    print("\nStarting Bookstore MAS Simulation...\n")
    model = BookstoreModel(num_customers=6, num_employees=1, seed=42)

    STEPS = 12
    for s in range(STEPS):
        print("\n" + "=" * 60)
        print(f"Simulation step {s+1}/{STEPS}")
        model.step()
        time.sleep(0.12)

    print("\nSimulation finished.\nFinal Ontology State (before reasoning):")
    for b in model.available_books:
        is_popular = "Yes" if onto.BestSellingBook in b.is_a else "No"
        is_low = "Yes" if onto.LowStockBook in b.is_a else "No"
        print(f" - '{b.HasTitle}': quantity={b.AvailableQuantity}, price={b.HasPrice}, Popular={is_popular}, LowStock={is_low}")

    # ---------------------------
    # Run the reasoner to infer SWRL facts (wrap safely)
    # ---------------------------
    print("\nRunning SWRL Reasoner to infer new facts...")
    try:
        # If java isn't on PATH or not set, you may need to set:
        # owlready2.JAVA_EXE = "C:\\Program Files\\Java\\jdk-17\\bin\\java.exe"
        with onto:
            sync_reasoner_pellet(infer_property_values=True, infer_data_property_values=True)
        print("Reasoning completed.")
    except Exception as e:
        print("Reasoner failed:", e)
        print("If this fails, make sure Java is installed and available. On Windows set owlready2.JAVA_EXE to your java.exe path.")

    print("\nFinal Ontology State (after reasoning):")
    for b in model.available_books:
        is_popular = "Yes" if onto.BestSellingBook in b.is_a else "No"
        is_low = "Yes" if onto.LowStockBook in b.is_a else "No"
        print(f" - '{b.HasTitle}': quantity={b.AvailableQuantity}, price={b.HasPrice}, Popular={is_popular}, LowStock={is_low}")

    print("\nCustomer Purchases (ontology):")
    for a in model.agent_list:
        if isinstance(a, CustomerAgent):
            purchases = [bk.HasTitle for bk in a.customer_onto.Purchases]
            print(f" - {a.customer_onto.HasName}: {', '.join(purchases) if purchases else 'Nothing'}")

    # Save ontology (with inferences)
    onto.save(file="bookstore_final_with_inferences.owl", format="rdfxml")
    print("\nOntology state saved to 'bookstore_final_with_inferences.owl' (may include inferred facts if reasoning succeeded).")
