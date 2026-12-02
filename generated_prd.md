# ShopSphere Order Tracking MVP

**Product:** ShopSphere

## Executive Summary

A baseline order tracking feature for ShopSphere allowing customers to view the lifecycle status of their orders and an estimated delivery date without requiring direct live carrier integration.

## Problem Statement

Customers cannot easily track their orders after checkout. This lack of delivery updates and estimated arrival dates causes customer uncertainty and drives up customer support inquiries regarding order status.

## Target Users

- ShopSphere registered customers checking past order progress
- Guest shoppers tracking orders using order confirmation details
- Internal customer support agents referencing baseline order status information

## Goals

- Allow customers to look up and view order status progression post-checkout.
- Display a calculated estimated delivery date range for all confirmed orders.
- Enable status transitions managed via internal order management workflows.

## Non-Goals

- Live GPS or map-based package location tracking.
- Direct API or webhook integration with external courier logistics systems.
- Automated delivery notification broadcasts via SMS or mobile push notifications.

## Scope Included

- Dedicated web-based order tracking status page.
- Standardized order state timeline: Order Placed, Processing, Shipped, Delivered, and Cancelled.
- Estimated delivery date calculation based on order creation date and preset delivery transit windows.
- Public order lookup by Order ID and customer email address.
- Direct secure tracking URL embedded in order confirmation emails.

## Scope Excluded

- Third-party courier API synchronization (e.g., FedEx, UPS, DHL).
- Customer-facing delivery address modification or cancellation requests from the tracking page.
- Returns and reverse logistics tracking.

## Functional Requirements

- The system must provide an order tracking page accessible by direct link or via a lookup form requiring Order ID and matching billing/shipping email.
- The tracking page must display the current order status using a milestone timeline: Order Placed, Processing, Shipped, Delivered, or Cancelled.
- The tracking page must display an Estimated Delivery Date range computed at order placement based on standard shipping window business rules.
- The system must provide an internal mechanism or API endpoint for administrators/operations staff to update order status and optionally attach a courier tracking number and external carrier URL.
- When an external tracking number is provided, the tracking page must display a hyperlink redirecting the user to the carrier website.
- The system must prevent unauthorized access to customer details by masking full address and payment information on the public tracking view.

## Non-Functional Requirements

- Page load time for the order tracking screen must be under 2 seconds on standard mobile and desktop broadband connections.
- The tracking page must be fully responsive across mobile, tablet, and desktop devices.
- Data privacy: The public lookup endpoint must implement rate limiting to protect against brute-force order scanning.

## Success Metrics

- 30% reduction in 'Where Is My Order' (WISMO) inbound customer support tickets within 60 days of launch.
- At least 50% of ordering customers visit the order tracking page at least once before delivery.
- Customer satisfaction score (CSAT) for post-purchase experience increases by at least 15%.

## Risks

- Estimated delivery dates may become inaccurate if internal operations fail to update order statuses in a timely manner.
- Customers may expect live transit milestones typically provided by integrated carrier portals.

## Dependencies

- Existing Order Data Service to retrieve order creation timestamp, customer email, and current state.
- Email Notification Service to include tracking page URLs in post-purchase confirmation emails.
- Internal admin order fulfillment tool to set order status transitions.

## Assumptions

- Internal fulfillment teams have a manual or batch process to transition order states from Placed through Delivered.
- Transit times can be reasonably estimated using static day-range business rules (e.g., 3-5 business days) configured per shipping method.
- External courier API integration will be addressed in a future development phase.

## Open Questions

- What specific delivery time ranges should be defined for standard versus expedited shipping tiers?
- Should customers who checked out as guests be able to save their order to an account created after checkout?
