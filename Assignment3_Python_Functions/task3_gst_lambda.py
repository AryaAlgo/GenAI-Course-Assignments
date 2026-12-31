# Task 3: Lambda Function - GST Calculator

# Return the price after adding 18% GST.
gst = lambda price: price + (0.18 * price)

print("Price after GST on 100:", gst(100))

# Extra: apply discount first, then add GST to the discounted price.
final_price_after_gst_and_discount = lambda price, discount: gst(
    price - (price * discount / 100)
)

print("Price after 10% discount and 18% GST on 100:", 
      final_price_after_gst_and_discount(100, 10))
